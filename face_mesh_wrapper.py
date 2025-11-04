import numpy as np
import os
import sys
sys.path.append('/ICT-FaceKit/Scripts')  # Adjust path
from ict_face_kit import ICTFaceKit  # Assuming this is the main module

class ICTFaceKitWrapper:
    def __init__(self, model_path):
        """Initialize ICT-FaceKit morphable model"""
        self.model = ICTFaceKit.load_model(model_path)
        self.num_identity_coeffs = 100  # ICT-FaceKit Light has 100 PCA modes
        self.num_expression_coeffs = 53  # 53 expression blend shapes
        
        # Expression mapping dictionary (MediaPipe to ICT-FaceKit)
        self.expression_mapping = self._create_expression_mapping()
        
    def _create_expression_mapping(self):
        """Map expression names to indices"""
        expressions = [
            'browDown_L', 'browDown_R', 'browInnerUp_L', 'browInnerUp_R',
            'browOuterUp_L', 'browOuterUp_R', 'cheekPuff_L', 'cheekPuff_R',
            'cheekSquint_L', 'cheekSquint_R', 'eyeBlink_L', 'eyeBlink_R',
            'eyeLookDown_L', 'eyeLookDown_R', 'eyeLookIn_L', 'eyeLookIn_R',
            'eyeLookOut_L', 'eyeLookOut_R', 'eyeLookUp_L', 'eyeLookUp_R',
            'eyeSquint_L', 'eyeSquint_R', 'eyeWide_L', 'eyeWide_R',
            'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
            'mouthClose', 'mouthDimple_L', 'mouthDimple_R', 'mouthFrown_L',
            'mouthFrown_R', 'mouthFunnel', 'mouthLeft', 'mouthLowerDown_L',
            'mouthLowerDown_R', 'mouthPress_L', 'mouthPress_R', 'mouthPucker',
            'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower',
            'mouthShrugUpper', 'mouthSmile_L', 'mouthSmile_R', 'mouthStretch_L',
            'mouthStretch_R', 'mouthUpperUp_L', 'mouthUpperUp_R', 'noseSneer_L',
            'noseSneer_R'
        ]
        return {expr: idx for idx, expr in enumerate(expressions)}
    
    def generate_mesh(self, identity_coeffs, expression_coeffs):
        """Generate mesh vertices from coefficients"""
        return self.model.generate_vertices(identity_coeffs, expression_coeffs)

