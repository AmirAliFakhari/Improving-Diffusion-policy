#!/usr/bin/env python
"""
Test script to verify pytorch3d works with the diffusion policy rotation transformer
"""

import sys
import numpy as np
import torch

def test_pytorch3d_with_rotation_transformer():
    print("=" * 60)
    print("Testing pytorch3d with Diffusion Policy RotationTransformer")
    print("=" * 60)
    
    # Test 1: Import check
    print("\n[Test 1] Importing pytorch3d...")
    try:
        import pytorch3d
        import pytorch3d.transforms as pt
        print(f"✓ pytorch3d {pytorch3d.__version__} imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import pytorch3d: {e}")
        return False
    
    # Test 2: Import RotationTransformer
    print("\n[Test 2] Importing RotationTransformer...")
    try:
        from diffusion_policy.model.common.rotation_transformer import RotationTransformer
        print("✓ RotationTransformer imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import RotationTransformer: {e}")
        return False
    
    # Test 3: Test axis_angle to rotation_6d (default)
    print("\n[Test 3] Testing axis_angle to rotation_6d conversion...")
    try:
        tf = RotationTransformer(from_rep='axis_angle', to_rep='rotation_6d')
        rotvec = np.random.uniform(-2*np.pi, 2*np.pi, size=(10, 3))
        rot6d = tf.forward(rotvec)
        new_rotvec = tf.inverse(rot6d)
        
        from scipy.spatial.transform import Rotation
        diff = Rotation.from_rotvec(rotvec) * Rotation.from_rotvec(new_rotvec).inv()
        dist = diff.magnitude()
        max_error = dist.max()
        
        if max_error < 1e-6:
            print(f"✓ axis_angle <-> rotation_6d conversion passed (max error: {max_error:.2e})")
        else:
            print(f"⚠ Conversion has high error: {max_error:.2e}")
            return False
    except Exception as e:
        print(f"✗ axis_angle to rotation_6d test failed: {e}")
        return False
    
    # Test 4: Test quaternion to rotation_6d
    print("\n[Test 4] Testing quaternion to rotation_6d conversion...")
    try:
        tf = RotationTransformer(from_rep='quaternion', to_rep='rotation_6d')
        # Generate random quaternions (w, x, y, z format)
        quats = np.random.randn(10, 4)
        quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
        
        rot6d = tf.forward(quats)
        new_quats = tf.inverse(rot6d)
        
        # Check shape
        assert rot6d.shape == (10, 6), f"Expected shape (10, 6), got {rot6d.shape}"
        assert new_quats.shape == (10, 4), f"Expected shape (10, 4), got {new_quats.shape}"
        print("✓ quaternion <-> rotation_6d conversion passed")
    except Exception as e:
        print(f"✗ quaternion to rotation_6d test failed: {e}")
        return False
    
    # Test 5: Test with PyTorch tensors
    print("\n[Test 5] Testing with PyTorch tensors...")
    try:
        tf = RotationTransformer(from_rep='axis_angle', to_rep='rotation_6d')
        rotvec_torch = torch.randn(10, 3)
        rot6d_torch = tf.forward(rotvec_torch)
        new_rotvec_torch = tf.inverse(rot6d_torch)
        
        assert isinstance(rot6d_torch, torch.Tensor), "Output should be a torch.Tensor"
        assert isinstance(new_rotvec_torch, torch.Tensor), "Output should be a torch.Tensor"
        print("✓ PyTorch tensor conversion passed")
    except Exception as e:
        print(f"✗ PyTorch tensor test failed: {e}")
        return False
    
    # Test 6: Test CUDA if available
    if torch.cuda.is_available():
        print("\n[Test 6] Testing with CUDA tensors...")
        try:
            tf = RotationTransformer(from_rep='axis_angle', to_rep='rotation_6d')
            rotvec_cuda = torch.randn(10, 3).cuda()
            rot6d_cuda = tf.forward(rotvec_cuda)
            new_rotvec_cuda = tf.inverse(rot6d_cuda)
            
            assert rot6d_cuda.is_cuda, "Output should be on CUDA"
            assert new_rotvec_cuda.is_cuda, "Output should be on CUDA"
            print("✓ CUDA tensor conversion passed")
        except Exception as e:
            print(f"✗ CUDA tensor test failed: {e}")
            return False
    else:
        print("\n[Test 6] CUDA not available, skipping CUDA test")
    
    # Test 7: Test matrix conversions
    print("\n[Test 7] Testing matrix conversions...")
    try:
        tf = RotationTransformer(from_rep='rotation_6d', to_rep='matrix')
        rot6d = np.random.randn(10, 6)
        mat = tf.forward(rot6d)
        mat_det = np.linalg.det(mat)
        
        # Check if determinants are close to 1 (valid rotation matrices)
        if np.allclose(mat_det, 1.0, atol=1e-5):
            print("✓ rotation_6d to matrix conversion produces valid rotation matrices")
        else:
            print(f"⚠ Matrix determinants are not close to 1: {mat_det}")
            return False
    except Exception as e:
        print(f"✗ Matrix conversion test failed: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("✅ All tests passed! pytorch3d is ready for training.")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = test_pytorch3d_with_rotation_transformer()
    sys.exit(0 if success else 1)

