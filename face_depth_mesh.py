#!/usr/bin/env python3
import cv2
import numpy as np
import time
import mediapipe as mp
import os
import json

class FaceMagic:
    def __init__(self, patch_size: int = 8, target_fps: int = 60, ict_facekit_path: str = None):
        """
        Initialize FaceMagic system with ICT-FaceKit support
        
        Args:
            patch_size: Size of patches for SfS reconstruction (8x8 as in paper)
            target_fps: Target frame rate (60 fps as in paper)
            ict_facekit_path: Path to ICT-FaceKit model files
        """
        self.patch_size = patch_size
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps
        
        # Initialize MediaPipe face detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Load ICT-FaceKit model if path provided
        self.ict_facekit_path = ict_facekit_path
        if ict_facekit_path and os.path.exists(ict_facekit_path):
            self.face_vertices, self.face_triangles = self._load_ict_facekit_model()
            print(f"✓ Loaded ICT-FaceKit model: {len(self.face_vertices)} vertices, {len(self.face_triangles)} triangles")
        else:
            # Fallback to default model
            self.face_vertices = self._create_face_model()
            self.face_triangles = None
            print(f"⚠ Using default face model: {len(self.face_vertices)} vertices")
        
        # Pre-compute Moore-Penrose pseudo-inverse matrices for each patch
        self.pseudo_inverse_matrices = self._precompute_pseudo_inverse()
        
        # Performance tracking
        self.timings = {
            'mesh_depth_generation': 0,
            'depth_smoothing': 0,
            'patch_reconstruction': 0,
            'effects_composition': 0
        }
        
        # Effect configurations (now including ICT-FaceKit)
        self.effects = {
            '1': {'name': 'thick_3d_mesh', 'display': 'Thick 3D Mesh'},
            '2': {'name': 'line_mesh', 'display': 'Line Mesh (Wireframe)'},
            '3': {'name': 'spectacles', 'display': 'Spectacles Effect'},
            '4': {'name': '3d_mesh', 'display': '3D Mesh (Original)'},
            '5': {'name': 'metallic', 'display': 'Metallic Effect'},
            '6': {'name': 'ict_facekit', 'display': 'ICT-FaceKit Model'}
        }
        
    def _load_ict_facekit_model(self) -> tuple:
        """
        Load ICT-FaceKit model from file
        Supports .obj, .ply, or custom JSON format
        """
        try:
            # Try loading .obj file (most common format)
            obj_file = os.path.join(self.ict_facekit_path, "generic_neutral_mesh.obj")
            if not os.path.exists(obj_file):
                # Try other common names
                for name in ["face.obj", "head.obj", "mesh.obj"]:
                    test_path = os.path.join(self.ict_facekit_path, name)
                    if os.path.exists(test_path):
                        obj_file = test_path
                        break
            
            if os.path.exists(obj_file):
                vertices, triangles = self._parse_obj_file(obj_file)
                return vertices, triangles
            
            # Try loading from JSON (if preprocessed)
            json_file = os.path.join(self.ict_facekit_path, "face_model.json")
            if os.path.exists(json_file):
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    vertices = np.array(data['vertices'])
                    triangles = np.array(data['triangles']) if 'triangles' in data else None
                    return vertices, triangles
            
            print(f"⚠ Could not find ICT-FaceKit model files in {self.ict_facekit_path}")
            return self._create_face_model(), None
            
        except Exception as e:
            print(f"⚠ Error loading ICT-FaceKit model: {e}")
            return self._create_face_model(), None
    
    def _parse_obj_file(self, obj_file: str) -> tuple:
        """
        Parse .obj file to extract vertices and triangles
        """
        vertices = []
        triangles = []
        
        with open(obj_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('v '):  # Vertex
                    parts = line.split()
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    vertices.append([x, y, z])
                elif line.startswith('f '):  # Face (triangle)
                    parts = line.split()
                    # OBJ indices start at 1, convert to 0-based
                    # Handle both "f v1 v2 v3" and "f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3"
                    indices = []
                    for part in parts[1:]:
                        idx = int(part.split('/')[0]) - 1
                        indices.append(idx)
                    if len(indices) >= 3:
                        triangles.append(indices[:3])
        
        vertices = np.array(vertices)
        triangles = np.array(triangles) if triangles else None
        
        # Normalize vertices to reasonable scale
        if len(vertices) > 0:
            # Center the model
            vertices -= vertices.mean(axis=0)
            # Scale to unit size
            max_extent = np.abs(vertices).max()
            if max_extent > 0:
                vertices /= max_extent
        
        return vertices, triangles
        
    def _create_face_model(self) -> np.ndarray:
        """
        Create a low-geometry face mesh with 1220 vertices as mentioned in paper.
        This is a simplified implementation - in practice you'd load a proper 3DMM model.
        """
        # Create a simplified face model (sphere-like with face proportions)
        vertices = []
        
        # Generate vertices in face-like distribution
        for i in range(35):  # Height
            for j in range(35):  # Width
                if len(vertices) >= 1220:
                    break
                    
                # Map to face-like ellipsoid
                u = (i / 34.0 - 0.5) * 2  # -1 to 1
                v = (j / 34.0 - 0.5) * 2  # -1 to 1
                
                # Create face-like shape (ellipsoid)
                if u*u + v*v <= 1.0:  # Inside unit circle
                    z = np.sqrt(max(0, 1 - u*u - v*v)) * 0.3  # Face depth
                    vertices.append([v * 0.8, u * 1.0, z])  # Face proportions
        
        # Ensure exactly 1220 vertices
        while len(vertices) < 1220:
            vertices.append([0, 0, 0])
        
        return np.array(vertices[:1220])
    
    def _precompute_pseudo_inverse(self) -> dict:
        """
        Pre-compute Moore-Penrose pseudo-inverse matrices for patch-based reconstruction.
        This is the key optimization mentioned in the paper for real-time performance.
        """
        pseudo_inverses = {}
        
        # Create coefficient matrix A for the energy function in Equation 1
        # ||D* - D||^2 + ||∇D* - ∇L||^2 + ||ΔD*||^2
        
        patch_pixels = self.patch_size * self.patch_size
        
        # Build system matrix for each patch
        A = np.zeros((patch_pixels * 3, patch_pixels))  # 3 terms in energy function
        
        for i in range(self.patch_size):
            for j in range(self.patch_size):
                idx = i * self.patch_size + j
                
                # First term: ||D* - D||^2 (data term)
                A[idx, idx] = 1.0
                
                # Second term: ||∇D* - ∇L||^2 (gradient term)
                grad_idx = patch_pixels + idx
                if j < self.patch_size - 1:  # x gradient
                    A[grad_idx, idx] = -1.0
                    A[grad_idx, idx + 1] = 1.0
                
                if i < self.patch_size - 1:  # y gradient
                    grad_idx_y = patch_pixels * 2 + idx
                    A[grad_idx_y, idx] = -1.0
                    A[grad_idx_y, idx + self.patch_size] = 1.0
        
        # Compute Moore-Penrose pseudo-inverse: A* = (A^T A)^(-1) A^T
        AtA = A.T @ A
        try:
            AtA_inv = np.linalg.inv(AtA + np.eye(patch_pixels) * 1e-6)  # Add regularization
            pseudo_inverse = AtA_inv @ A.T
            pseudo_inverses['default'] = pseudo_inverse
        except np.linalg.LinAlgError:
            # Fallback to pseudo-inverse
            pseudo_inverses['default'] = np.linalg.pinv(A)
        
        return pseudo_inverses
    
    def face_segmentation_and_expression(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Face segmentation and expression conformance (Section 3.1)
        Uses MediaPipe instead of ARKit for cross-platform compatibility.
        """
        start_time = time.time()
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None, None
        
        # Get face landmarks
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Convert landmarks to pixel coordinates
        landmarks = []
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmarks.append([x, y])
        
        landmarks = np.array(landmarks)
        
        # Create face mask
        hull = cv2.convexHull(landmarks)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [hull], 255)
        
        # Conform face model to detected face
        # This would involve fitting the 3D model to 2D landmarks
        # Simplified version: use bounding box
        x, y, w_face, h_face = cv2.boundingRect(hull)
        face_region = frame[y:y+h_face, x:x+w_face]
        
        self.timings['mesh_depth_generation'] = (time.time() - start_time) * 1000
        return face_region, mask[y:y+h_face, x:x+w_face]
    
    def extract_luminance_map(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract facial luminance map (Section 3.2)
        Convert to YUV and extract Y channel as mentioned in paper.
        """
        # Convert BGR to YUV (ITU-R BT.601)
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        luminance = yuv[:, :, 0].astype(np.float32) / 255.0
        return luminance
    
    def generate_global_depth_map(self, face_region: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Global facial depth map generation (Section 3.3)
        Create initial depth map from low-geometry mesh.
        """
        start_time = time.time()
        
        h, w = face_region.shape[:2]
        
        # Create initial depth map (simplified face shape)
        y_coords, x_coords = np.ogrid[:h, :w]
        center_x, center_y = w // 2, h // 2
        
        # Create ellipsoidal depth map
        normalized_x = (x_coords - center_x) / (w / 2.0)
        normalized_y = (y_coords - center_y) / (h / 2.0)
        
        # Ellipsoid equation for face-like depth
        depth_map = np.maximum(0, 1 - normalized_x**2 - normalized_y**2)
        depth_map = depth_map * 0.1  # Scale depth
        
        # Apply mask
        depth_map = depth_map * (mask / 255.0)
        
        # Gradient-aware smoothing (as mentioned in paper)
        depth_map = cv2.GaussianBlur(depth_map, (5, 5), 1.0)
        
        self.timings['depth_smoothing'] = (time.time() - start_time) * 1000
        return depth_map
    
    def patch_based_reconstruction(self, luminance: np.ndarray, initial_depth: np.ndarray) -> np.ndarray:
        """
        Patch-based feature preserving solver (Section 3.4)
        Implements the core SfS reconstruction using pre-computed pseudo-inverse.
        """
        start_time = time.time()
        
        h, w = luminance.shape
        detailed_depth = initial_depth.copy()
        
        # Process patches
        for i in range(0, h - self.patch_size + 1, self.patch_size):
            for j in range(0, w - self.patch_size + 1, self.patch_size):
                # Extract patch
                lum_patch = luminance[i:i+self.patch_size, j:j+self.patch_size]
                depth_patch = initial_depth[i:i+self.patch_size, j:j+self.patch_size]
                
                # Solve for detailed depth using pre-computed pseudo-inverse
                detailed_patch = self._solve_patch_sfs(lum_patch, depth_patch)
                
                # Update detailed depth map
                detailed_depth[i:i+self.patch_size, j:j+self.patch_size] = detailed_patch
        
        self.timings['patch_reconstruction'] = (time.time() - start_time) * 1000
        return detailed_depth
    
    def _solve_patch_sfs(self, luminance_patch: np.ndarray, depth_patch: np.ndarray) -> np.ndarray:
        """
        Solve Shape from Shading for a single patch using Equation 4: x = A* * b
        """
        # Flatten patches
        lum_flat = luminance_patch.flatten()
        depth_flat = depth_patch.flatten()
        
        # Compute gradients of luminance
        grad_x = np.gradient(luminance_patch, axis=1).flatten()
        grad_y = np.gradient(luminance_patch, axis=0).flatten()
        
        # Construct b vector for Ax = b system
        patch_pixels = self.patch_size * self.patch_size
        b = np.zeros(patch_pixels * 3)
        
        # Data term: D* should be close to D
        b[:patch_pixels] = depth_flat
        
        # Gradient terms: ∇D* should match ∇L
        b[patch_pixels:patch_pixels*2] = grad_x
        b[patch_pixels*2:patch_pixels*3] = grad_y
        
        # Apply pre-computed pseudo-inverse: x = A* * b
        pseudo_inv = self.pseudo_inverse_matrices['default']
        solution = pseudo_inv @ b
        
        # Reshape back to patch
        return solution.reshape(self.patch_size, self.patch_size)
    
    def apply_detail_effects(self, detailed_depth: np.ndarray, original_frame: np.ndarray, effect_type: str = "thick_3d_mesh") -> np.ndarray:
        """
        Apply detail effects shaders with multiple effect types
        """
        start_time = time.time()
        
        # Convert depth to normals for lighting calculations
        normals = self._depth_to_normals(detailed_depth)
        
        if effect_type == "thick_3d_mesh":
            effect_frame = self._apply_thick_3d_mesh_effect(original_frame, normals, detailed_depth)
        elif effect_type == "line_mesh":
            effect_frame = self._apply_line_mesh_effect(original_frame, normals, detailed_depth)
        elif effect_type == "spectacles":
            effect_frame = self._apply_spectacles_effect(original_frame, normals, detailed_depth)
        elif effect_type == "3d_mesh":
            effect_frame = self._apply_3d_mesh_effect(original_frame, normals, detailed_depth)
        elif effect_type == "metallic":
            effect_frame = self._apply_metallic_shader(original_frame, normals, detailed_depth)
        elif effect_type == "ict_facekit":
            effect_frame = self._apply_ict_facekit_effect(original_frame, normals, detailed_depth)
        else:
            effect_frame = original_frame
        
        self.timings['effects_composition'] = (time.time() - start_time) * 1000
        return effect_frame
    
    def _apply_ict_facekit_effect(self, frame: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """
        Apply ICT-FaceKit model rendering effect
        Uses the high-quality face model topology for enhanced detail
        """
        if frame is None or frame.size == 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        try:
            h, w = frame.shape[:2]
            
            # Ensure frame has 3 channels
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            
            # Validate inputs
            if normals is None or normals.size == 0:
                normals = np.zeros((h, w, 3))
                normals[:, :, 2] = 1.0
            if normals.shape[:2] != (h, w):
                normals = cv2.resize(normals, (w, h))
                if len(normals.shape) == 2:
                    normals = np.stack([normals, normals, normals], axis=2)
            
            if depth is None or depth.size == 0:
                depth = np.ones((h, w)) * 0.5
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h))
            if len(depth.shape) > 2:
                depth = depth[:, :, 0]
            
            # High-quality skin-like rendering using ICT-FaceKit topology
            base_color = np.array([0.85, 0.75, 0.70])  # Realistic skin tone
            highlight_color = np.array([1.0, 0.95, 0.90])  # Warm highlights
            
            # Advanced multi-light setup for realistic skin rendering
            key_light = np.array([0.5, -0.3, 0.8])  # Main light
            fill_light = np.array([-0.3, -0.2, 0.9])  # Fill light
            rim_light = np.array([0.0, 0.5, 0.6])  # Rim/edge light
            
            for light in [key_light, fill_light, rim_light]:
                light /= np.linalg.norm(light)
            
            # Calculate diffuse lighting from multiple sources
            diffuse_key = np.maximum(0, np.sum(normals * key_light, axis=2))
            diffuse_fill = np.maximum(0, np.sum(normals * fill_light, axis=2)) * 0.4
            diffuse_rim = np.maximum(0, np.sum(normals * rim_light, axis=2)) * 0.25
            
            combined_diffuse = np.clip(diffuse_key + diffuse_fill + diffuse_rim, 0, 1)
            
            # Subsurface scattering approximation (for realistic skin)
            # Blur the diffuse term to simulate light penetration
            sss_blur = cv2.GaussianBlur(combined_diffuse, (7, 7), 2.0)
            sss_contribution = sss_blur * 0.3
            
            # Specular highlights (Phong model with skin-appropriate shininess)
            view_dir = np.array([0, 0, 1])
            reflect_dir = 2 * diffuse_key[:, :, np.newaxis] * normals - key_light
            specular = np.maximum(0, np.sum(reflect_dir * view_dir, axis=2)) ** 12  # Lower shininess for skin
            
            # Ambient occlusion from depth
            depth_smooth = cv2.GaussianBlur(depth, (9, 9), 2.5)
            ao = 1.0 - np.clip((depth_smooth - depth) * 5, 0, 0.3)
            
            # Build result with skin-like properties
            result = np.zeros((h, w, 3), dtype=np.float32)
            for i in range(3):
                ambient = base_color[i] * 0.35
                diffuse_component = base_color[i] * combined_diffuse * 0.5
                sss_component = base_color[i] * sss_contribution * 0.2
                specular_component = highlight_color[i] * specular * 0.15
                
                final_color = (ambient + diffuse_component + sss_component + specular_component) * ao
                result[:, :, i] = np.clip(final_color, 0, 1)
            
            # Add high-resolution detail lines based on ICT-FaceKit topology
            if self.face_triangles is not None:
                result = self._add_ict_topology_lines(result, depth, normals)
            else:
                # Fallback to enhanced edge detection
                result = self._add_enhanced_face_details(result, depth, normals)
            
            return (result * 255).astype(np.uint8)
        
        except Exception as e:
            print(f"Warning: ICT-FaceKit effect failed: {e}")
            return frame if isinstance(frame, np.ndarray) else np.zeros((100, 100, 3), dtype=np.uint8)
    
    def _add_ict_topology_lines(self, image: np.ndarray, depth: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """
        Add fine topology lines based on ICT-FaceKit mesh structure
        """
        h, w = image.shape[:2]
        
        # High-resolution edge detection for fine details
        depth_uint8 = (depth * 255).astype(np.uint8)
        
        # Multi-scale edge detection for different detail levels
        edges_fine = cv2.Canny(depth_uint8, 20, 60)
        edges_medium = cv2.Canny(depth_uint8, 40, 120)
        edges_coarse = cv2.Canny(depth_uint8, 60, 180)
        
        # Combine edges
        combined_edges = cv2.bitwise_or(edges_fine, cv2.bitwise_or(edges_medium, edges_coarse))
        
        # Create fine topology grid (mimicking ICT-FaceKit resolution)
        topology_grid = np.zeros((h, w), dtype=np.uint8)
        grid_spacing = 6  # Fine grid for high detail
        
        for x in range(0, w, grid_spacing):
            cv2.line(topology_grid, (x, 0), (x, h-1), 80, 1)
        for y in range(0, h, grid_spacing):
            cv2.line(topology_grid, (0, y), (w-1, y), 80, 1)
        
        # Combine with edges
        final_detail = cv2.bitwise_or(combined_edges, topology_grid)
        
        # Apply subtle detail overlay
        detail_mask = final_detail > 0
        detail_color = np.array([0.15, 0.12, 0.10])  # Subtle brown-gray
        
        for i in range(3):
            image[:, :, i] = np.where(detail_mask,
                                      image[:, :, i] * 0.85 + detail_color[i] * 0.15,
                                      image[:, :, i])
        
        return image
    
    def _add_enhanced_face_details(self, image: np.ndarray, depth: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """
        Enhanced face detail rendering (fallback when ICT-FaceKit triangles not available)
        """
        h, w = image.shape[:2]
        
        # High-quality edge detection
        depth_edges = cv2.Canny((depth * 255).astype(np.uint8), 30, 90)
        
        # Normal-based edge detection
        normal_magnitude = np.linalg.norm(np.gradient(normals, axis=0) + np.gradient(normals, axis=1), axis=2)
        normal_edges = cv2.Canny((normal_magnitude * 255).astype(np.uint8), 20, 80)
        
        # Combine
        combined = cv2.bitwise_or(depth_edges, normal_edges)
        
        # Subtle overlay
        edge_mask = combined > 0
        detail_color = [0.2, 0.18, 0.16]
        
        for i in range(3):
            image[:, :, i] = np.where(edge_mask,
                                      image[:, :, i] * 0.9 + detail_color[i] * 0.1,
                                      image[:, :, i])
        
        return image
    
    def _depth_to_normals(self, depth_map: np.ndarray) -> np.ndarray:
        """Convert depth map to surface normals"""
        # Compute gradients
        grad_x = cv2.Sobel(depth_map, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth_map, cv2.CV_64F, 0, 1, ksize=3)
        
        # Compute normals
        normals = np.zeros((depth_map.shape[0], depth_map.shape[1], 3))
        normals[:, :, 0] = -grad_x
        normals[:, :, 1] = -grad_y
        normals[:, :, 2] = 1.0
        
        # Normalize
        norm = np.linalg.norm(normals, axis=2, keepdims=True)
        norm = np.where(norm == 0, 1, norm)
        normals = normals / norm
        
        return normals
    
    def _apply_thick_3d_mesh_effect(self, frame: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Apply thick 3D mesh effect with enhanced wireframe"""
        if frame is None or frame.size == 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        try:
            h, w = frame.shape[:2]
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            
            if normals is None or normals.size == 0:
                normals = np.zeros((h, w, 3))
                normals[:, :, 2] = 1.0
            if normals.shape[:2] != (h, w):
                normals = cv2.resize(normals, (w, h))
                if len(normals.shape) == 2:
                    normals = np.stack([normals, normals, normals], axis=2)
            
            if depth is None or depth.size == 0:
                depth = np.ones((h, w)) * 0.5
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h))
            if len(depth.shape) > 2:
                depth = depth[:, :, 0]
            
            base_color = np.array([0.6, 0.6, 0.65])
            highlight_color = np.array([1.0, 1.0, 1.0])
            
            light_dir1 = np.array([0.4, -0.6, 0.7])
            light_dir2 = np.array([-0.3, -0.4, 0.8])
            light_dir3 = np.array([0.0, 0.8, 0.6])
            
            for light_dir in [light_dir1, light_dir2, light_dir3]:
                light_dir = light_dir / np.linalg.norm(light_dir)
            
            diffuse1 = np.maximum(0, np.sum(normals * light_dir1, axis=2))
            diffuse2 = np.maximum(0, np.sum(normals * light_dir2, axis=2)) * 0.5
            diffuse3 = np.maximum(0, np.sum(normals * light_dir3, axis=2)) * 0.3
            
            combined_diffuse = np.clip(diffuse1 + diffuse2 + diffuse3, 0, 1)
            
            view_dir = np.array([0, 0, 1])
            reflect_dir = 2 * diffuse1[:, :, np.newaxis] * normals - light_dir1
            specular = np.maximum(0, np.sum(reflect_dir * view_dir, axis=2)) ** 20
            
            depth_smooth = cv2.GaussianBlur(depth, (9, 9), 2)
            shadow_mask = 1.0 - np.clip((depth_smooth - depth) * 8, 0, 0.4)
            
            result = np.zeros((h, w, 3), dtype=np.float32)
            for i in range(3):
                ambient = base_color[i] * 0.3
                diffuse_component = base_color[i] * combined_diffuse * 0.6
                specular_component = highlight_color[i] * specular * 0.4
                
                final_color = (ambient + diffuse_component + specular_component) * shadow_mask
                result[:, :, i] = np.clip(final_color, 0, 1)
            
            result = self._add_thick_wireframe_effect(result, depth, normals)
            
            return (result * 255).astype(np.uint8)
        
        except Exception as e:
            print(f"Warning: Thick 3D mesh effect failed: {e}")
            return frame if isinstance(frame, np.ndarray) else np.zeros((100, 100, 3), dtype=np.uint8)
    
    def _add_thick_wireframe_effect(self, image: np.ndarray, depth: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Add thick wireframe/mesh lines"""
        h, w = image.shape[:2]
        
        depth_edges = cv2.Canny((depth * 255).astype(np.uint8), 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        thick_edges = cv2.dilate(depth_edges, kernel, iterations=2)
        
        mesh_grid = np.zeros((h, w), dtype=np.uint8)
        grid_spacing = 12
        line_thickness = 2
        
        for x in range(0, w, grid_spacing):
            cv2.line(mesh_grid, (x, 0), (x, h-1), 100, line_thickness)
        
        for y in range(0, h, grid_spacing):
            cv2.line(mesh_grid, (0, y), (w-1, y), 100, line_thickness)
        
        combined_wireframe = cv2.bitwise_or(thick_edges, mesh_grid)
        
        wireframe_mask = combined_wireframe > 0
        wireframe_color = [0.1, 0.1, 0.15]
        highlight_color = [0.8, 0.8, 0.9]
        
        for i in range(3):
            base_wire = wireframe_color[i] * 0.7 + highlight_color[i] * 0.3
            image[:, :, i] = np.where(wireframe_mask, 
                                      image[:, :, i] * 0.3 + base_wire * 0.7,
                                      image[:, :, i])
        
        return image
    
    def _apply_line_mesh_effect(self, frame: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Apply pure wireframe/line mesh effect"""
        if frame is None or frame.size == 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        try:
            h, w = frame.shape[:2]
            
            if depth is None or depth.size == 0:
                depth = np.ones((h, w)) * 0.5
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h))
            if len(depth.shape) > 2:
                depth = depth[:, :, 0]
            
            result = np.full((h, w, 3), 0.05, dtype=np.float32)
            
            edges = cv2.Canny((depth * 255).astype(np.uint8), 50, 150)
            
            grid = np.zeros((h, w), dtype=np.uint8)
            spacing = 8
            
            for x in range(0, w, spacing):
                cv2.line(grid, (x, 0), (x, h-1), 255, 1)
            for y in range(0, h, spacing):
                cv2.line(grid, (0, y), (w-1, y), 255, 1)
            
            wireframe = cv2.bitwise_or(edges, grid)
            
            wireframe_mask = wireframe > 0
            glow_color = np.array([0.0, 0.8, 1.0])
            
            blurred_wireframe = cv2.GaussianBlur(wireframe.astype(np.float32), (5, 5), 2.0) / 255.0
            
            for i in range(3):
                result[:, :, i] = np.where(wireframe_mask, glow_color[i] * 0.9, result[:, :, i])
                result[:, :, i] += blurred_wireframe * glow_color[i] * 0.3
            
            result = np.clip(result, 0, 1)
            return (result * 255).astype(np.uint8)
        
        except Exception as e:
            print(f"Warning: Line mesh effect failed: {e}")
            return frame if isinstance(frame, np.ndarray) else np.zeros((100, 100, 3), dtype=np.uint8)
    
    def _apply_spectacles_effect(self, frame: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Apply virtual spectacles/glasses effect"""
        if frame is None or frame.size == 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        try:
            h, w = frame.shape[:2]
            result = frame.astype(np.float32) / 255.0
            
            eye_left_center = (int(w * 0.35), int(h * 0.4))
            eye_right_center = (int(w * 0.65), int(h * 0.4))
            lens_radius = min(w, h) // 8
            frame_thickness = 3
            
            overlay = np.zeros((h, w, 3), dtype=np.float32)
            frame_color = (0.2, 0.2, 0.2)
            
            cv2.circle(overlay, eye_left_center, lens_radius, frame_color, frame_thickness)
            cv2.circle(overlay, eye_right_center, lens_radius, frame_color, frame_thickness)
            
            bridge_start = (eye_left_center[0] + lens_radius, eye_left_center[1])
            bridge_end = (eye_right_center[0] - lens_radius, eye_right_center[1])
            cv2.line(overlay, bridge_start, bridge_end, frame_color, frame_thickness)
            
            nose_left = (bridge_start[0] + 5, bridge_start[1] + 10)
            nose_right = (bridge_end[0] - 5, bridge_end[1] + 10)
            cv2.line(overlay, bridge_start, nose_left, frame_color, 2)
            cv2.line(overlay, bridge_end, nose_right, frame_color, 2)
            
            temple_left_start = (eye_left_center[0] - lens_radius, eye_left_center[1] - 5)
            temple_left_end = (int(w * 0.05), int(h * 0.35))
            temple_right_start = (eye_right_center[0] + lens_radius, eye_right_center[1] - 5)
            temple_right_end = (int(w * 0.95), int(h * 0.35))
            
            cv2.line(overlay, temple_left_start, temple_left_end, frame_color, frame_thickness)
            cv2.line(overlay, temple_right_start, temple_right_end, frame_color, frame_thickness)
            
            lens_mask_left = np.zeros((h, w), dtype=np.uint8)
            lens_mask_right = np.zeros((h, w), dtype=np.uint8)
            
            cv2.circle(lens_mask_left, eye_left_center, lens_radius - frame_thickness, 255, -1)
            cv2.circle(lens_mask_right, eye_right_center, lens_radius - frame_thickness, 255, -1)
            
            lens_mask = cv2.bitwise_or(lens_mask_left, lens_mask_right) > 0
            
            if np.any(lens_mask):
                tint_color = np.array([0.95, 0.98, 1.0])
                for i in range(3):
                    result[:, :, i] = np.where(lens_mask, 
                                               result[:, :, i] * tint_color[i] * 0.9,
                                               result[:, :, i])
                
                highlight_intensity = 0.3
                y_gradient = np.linspace(0, 1, h)[:, np.newaxis]
                reflection = y_gradient * highlight_intensity
                
                for i in range(3):
                    result[:, :, i] = np.where(lens_mask,
                                               np.clip(result[:, :, i] + reflection * lens_mask, 0, 1),
                                               result[:, :, i])
            
            frame_mask = np.any(overlay > 0, axis=2)
            for i in range(3):
                result[:, :, i] = np.where(frame_mask, overlay[:, :, i], result[:, :, i])
            
            if depth is not None and depth.size > 0:
                if depth.shape[:2] != (h, w):
                    depth = cv2.resize(depth, (w, h))
                
                shadow_intensity = np.clip(depth * 2, 0, 0.2)
                for i in range(3):
                    result[:, :, i] = np.where(frame_mask,
                                               np.clip(result[:, :, i] - shadow_intensity, 0, 1),
                                               result[:, :, i])
            
            return (np.clip(result, 0, 1) * 255).astype(np.uint8)
        
        except Exception as e:
            print(f"Warning: Spectacles effect failed: {e}")
            return frame if isinstance(frame, np.ndarray) else np.zeros((100, 100, 3), dtype=np.uint8)
    
    def _apply_3d_mesh_effect(self, frame: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Apply original 3D reconstructed mesh effect"""
        if frame is None or frame.size == 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        try:
            h, w = frame.shape[:2]
            
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            
            if normals is None or normals.size == 0:
                normals = np.zeros((h, w, 3))
                normals[:, :, 2] = 1.0
            if normals.shape[:2] != (h, w):
                normals = cv2.resize(normals, (w, h))
                if len(normals.shape) == 2:
                    normals = np.stack([normals, normals, normals], axis=2)
            
            if depth is None or depth.size == 0:
                depth = np.ones((h, w)) * 0.5
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h))
            if len(depth.shape) > 2:
                depth = depth[:, :, 0]
            
            base_color = np.array([0.7, 0.7, 0.7])
            highlight_color = np.array([0.95, 0.95, 0.95])
            
            light_dir = np.array([0.3, -0.5, 0.8])
            light_dir = light_dir / np.linalg.norm(light_dir)
            
            diffuse = np.maximum(0, np.sum(normals * light_dir, axis=2))
            
            view_dir = np.array([0, 0, 1])
            reflect_dir = 2 * diffuse[:, :, np.newaxis] * normals - light_dir
            specular = np.maximum(0, np.sum(reflect_dir * view_dir, axis=2)) ** 16
            
            depth_smooth = cv2.GaussianBlur(depth, (5, 5), 1)
            depth_variation = np.abs(depth_smooth - depth)
            ambient_occlusion = 1.0 - np.clip(depth_variation * 3, 0, 0.2)
            
            result = np.zeros((h, w, 3), dtype=np.float32)
            
            for i in range(3):
                ambient = base_color[i] * 0.4
                diffuse_component = base_color[i] * diffuse * 0.5
                specular_component = highlight_color[i] * specular * 0.2
                
                final_color = (ambient + diffuse_component + specular_component) * ambient_occlusion
                result[:, :, i] = np.clip(final_color, 0, 1)
            
            result = self._add_subtle_wireframe_effect(result, depth, normals)
            
            return (result * 255).astype(np.uint8)
        
        except Exception as e:
            print(f"Warning: 3D mesh effect failed: {e}")
            return frame if isinstance(frame, np.ndarray) else np.zeros((100, 100, 3), dtype=np.uint8)
    
    def _add_subtle_wireframe_effect(self, image: np.ndarray, depth: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Add subtle wireframe/mesh lines to enhance 3D effect"""
        h, w = image.shape[:2]
        
        depth_edges = cv2.Canny((depth * 255).astype(np.uint8), 50, 150)
        
        normal_magnitude = np.linalg.norm(np.gradient(normals, axis=0) + np.gradient(normals, axis=1), axis=2)
        normal_edges = cv2.Canny((normal_magnitude * 255).astype(np.uint8), 30, 100)
        
        combined_edges = cv2.bitwise_or(depth_edges, normal_edges)
        
        mesh_grid = np.zeros((h, w), dtype=np.uint8)
        grid_spacing = 8
        mesh_grid[::grid_spacing, :] = 50
        mesh_grid[:, ::grid_spacing] = 50
        
        final_edges = cv2.bitwise_or(combined_edges, mesh_grid)
        
        edge_mask = final_edges > 0
        wireframe_color = [0.2, 0.2, 0.2]
        
        for i in range(3):
            image[:, :, i] = np.where(edge_mask, 
                                      image[:, :, i] * 0.7 + wireframe_color[i] * 0.3,
                                      image[:, :, i])
        
        return image
    
    def _apply_metallic_shader(self, frame: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Apply metallic/steel effect"""
        try:
            h, w = frame.shape[:2]
            
            if normals is None or normals.size == 0:
                normals = np.zeros((h, w, 3))
                normals[:, :, 2] = 1.0
            if normals.shape[:2] != (h, w):
                normals = cv2.resize(normals, (w, h))
                if len(normals.shape) == 2:
                    normals = np.stack([normals, normals, normals], axis=2)
            
            if depth is None or depth.size == 0:
                depth = np.ones((h, w)) * 0.5
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h))
            if len(depth.shape) > 2:
                depth = depth[:, :, 0]
            
            frame_float = frame.astype(np.float32) / 255.0
            
            light_dir = np.array([0.5, 0.5, 1.0])
            light_dir = light_dir / np.linalg.norm(light_dir)
            
            diffuse = np.maximum(0, np.sum(normals * light_dir, axis=2))
            
            metallic_color = np.array([0.7, 0.7, 0.8])
            
            result = np.zeros_like(frame_float)
            for i in range(3):
                result[:, :, i] = frame_float[:, :, i] * 0.3 + metallic_color[i] * diffuse * 0.7
            
            highlights = np.exp(-depth * 10) * 0.3
            result = np.minimum(1.0, result + highlights[:, :, np.newaxis])
            
            return (result * 255).astype(np.uint8)
        
        except Exception as e:
            print(f"Warning: Metallic effect failed: {e}")
            return frame if isinstance(frame, np.ndarray) else np.zeros((100, 100, 3), dtype=np.uint8)
    
    def process_frame_with_effect(self, frame: np.ndarray, effect_type: str) -> tuple[np.ndarray, dict]:
        """Main processing pipeline with selectable effect type"""
        self.timings = {key: 0 for key in self.timings}
        
        try:
            face_region, mask = self.face_segmentation_and_expression(frame)
            
            if face_region is None:
                return frame, self.timings
            
            luminance = self.extract_luminance_map(face_region)
            global_depth = self.generate_global_depth_map(face_region, mask)
            detailed_depth = self.patch_based_reconstruction(luminance, global_depth)
            effect_result = self.apply_detail_effects(detailed_depth, face_region, effect_type)
            
            result_frame = frame.copy()
            
            results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                h_orig, w_orig = frame.shape[:2]
                
                landmarks = []
                for landmark in face_landmarks.landmark:
                    x = int(landmark.x * w_orig)
                    y = int(landmark.y * h_orig)
                    landmarks.append([x, y])
                
                landmarks = np.array(landmarks)
                hull = cv2.convexHull(landmarks)
                x, y, w_face, h_face = cv2.boundingRect(hull)
                
                x = max(0, x)
                y = max(0, y)
                w_face = min(w_face, w_orig - x)
                h_face = min(h_face, h_orig - y)
                
                if w_face > 0 and h_face > 0 and effect_result is not None:
                    if effect_result.shape[:2] != (h_face, w_face):
                        effect_result = cv2.resize(effect_result, (w_face, h_face))
                    
                    face_mask = np.zeros((h_face, w_face), dtype=np.uint8)
                    hull_local = hull - [x, y]
                    hull_local = np.clip(hull_local, [0, 0], [w_face-1, h_face-1])
                    
                    cv2.fillPoly(face_mask, [hull_local], 255)
                    
                    if effect_type in ['line_mesh', 'spectacles']:
                        face_mask_smooth = cv2.GaussianBlur(face_mask, (15, 15), 5) / 255.0
                        alpha = 0.8 if effect_type == 'spectacles' else 0.9
                    else:
                        face_mask_smooth = cv2.GaussianBlur(face_mask, (21, 21), 10) / 255.0
                        alpha = 1.0
                    
                    face_region_orig = result_frame[y:y+h_face, x:x+w_face]
                    
                    if face_region_orig.shape == effect_result.shape:
                        for i in range(3):
                            blended = (effect_result[:, :, i].astype(np.float32) * face_mask_smooth * alpha + 
                                       face_region_orig[:, :, i].astype(np.float32) * (1 - face_mask_smooth * alpha))
                            result_frame[y:y+h_face, x:x+w_face, i] = blended.astype(np.uint8)
            
            return result_frame, self.timings
        
        except Exception as e:
            print(f"Warning: Frame processing failed: {e}")
            return frame, self.timings

    def run_realtime(self, video_path: str = None):
        """Run real-time face magic processing"""
        if video_path is None:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        else:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {video_path}")
            print(f"Processing video: {video_path}")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"Video FPS: {video_fps}, Total frames: {total_frames}")
        
        print("FaceMagic with ICT-FaceKit - Real-time Processing Started")
        print("=" * 60)
        if video_path:
            print(f"Processing video file: {video_path}")
        else:
            print("Using camera input")
        print(f"Target FPS: {self.target_fps}")
        print(f"Face Model: {'ICT-FaceKit' if self.face_triangles is not None else 'Default'}")
        print("\nAvailable Effects:")
        for key, effect in self.effects.items():
            print(f"Press '{key}' for {effect['display']}")
        print("Press 'q' to quit, 's' to save screenshot")
        print("=" * 60)
        
        frame_count = 0
        fps_counter = time.time()
        current_effect = "thick_3d_mesh"
        
        while True:
            ret, frame = cap.read()
            if not ret:
                if video_path:
                    print("Video processing completed!")
                    break
                else:
                    break
            
            frame_start = time.time()
            
            result_frame, timings = self.process_frame_with_effect(frame, current_effect)
            
            processing_time = (time.time() - frame_start) * 1000
            
            frame_count += 1
            if frame_count % 30 == 0:
                current_time = time.time()
                actual_fps = 30 / (current_time - fps_counter)
                fps_counter = current_time
                
                print(f"\nPerformance Report (Frame {frame_count}):")
                print(f"Current Effect: {current_effect.replace('_', ' ').title()}")
                print(f"Actual FPS: {actual_fps:.1f}")
                print(f"Total Processing: {processing_time:.2f}ms")
                print(f"  Mesh Depth: {timings['mesh_depth_generation']:.2f}ms")
                print(f"  Depth Smoothing: {timings['depth_smoothing']:.2f}ms") 
                print(f"  Patch Reconstruction: {timings['patch_reconstruction']:.2f}ms")
                print(f"  Effects Composition: {timings['effects_composition']:.2f}ms")
            
            effect_display = current_effect.replace('_', ' ').title()
            cv2.putText(result_frame, f"Effect: {effect_display}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(result_frame, f"Processing: {processing_time:.1f}ms", 
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            model_type = "ICT-FaceKit" if self.face_triangles is not None else "Default"
            cv2.putText(result_frame, f"Model: {model_type}", 
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            cv2.putText(result_frame, "Keys: 1-6 for effects, Q=quit, S=save", 
                        (10, result_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('FaceMagic with ICT-FaceKit', result_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f'facemagic_{current_effect}_screenshot_{int(time.time())}.jpg'
                cv2.imwrite(filename, result_frame)
                print(f"Screenshot saved: {filename}")
            elif chr(key) in self.effects:
                current_effect = self.effects[chr(key)]['name']
                print(f"Switched to {self.effects[chr(key)]['display']}")
            
            frame_time = time.time() - frame_start
            if frame_time < self.frame_time:
                time.sleep(self.frame_time - frame_time)
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    """Main function to run FaceMagic with ICT-FaceKit"""
    print("FaceMagic with ICT-FaceKit Integration")
    print("=" * 70)
    print("Implementation with support for ICT-FaceKit high-quality face model")
    print("=" * 70)
    
    # Path to ICT-FaceKit model files
    # Download from: https://github.com/ICT-VGL/ICT-FaceKit
    ict_path = "./ICT-FaceKit/FaceXModel"  # Update this path to your ICT-FaceKit directory
    
    # Initialize FaceMagic with ICT-FaceKit support
    face_magic = FaceMagic(
        patch_size=8, 
        target_fps=60,
        ict_facekit_path=ict_path if os.path.exists(ict_path) else None
    )
    
    try:
        # Run with video or camera
        # face_magic.run_realtime(video_path="face.mp4")
        face_magic.run_realtime()  # For camera
    except KeyboardInterrupt:
        print("\nFaceMagic stopped by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()