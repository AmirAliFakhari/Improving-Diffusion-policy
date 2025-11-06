#!/usr/bin/env python
"""
Verification script for pytorch3d installation
"""
import sys

def verify_pytorch3d():
    print("=" * 50)
    print("PyTorch3D Installation Verification")
    print("=" * 50)
    
    # Check PyTorch
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
        print(f"✓ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✓ CUDA version: {torch.version.cuda}")
    except ImportError as e:
        print(f"✗ PyTorch not found: {e}")
        sys.exit(1)
    
    # Check pytorch3d
    try:
        import pytorch3d
        print(f"✓ pytorch3d version: {pytorch3d.__version__}")
    except ImportError as e:
        print(f"✗ pytorch3d not found: {e}")
        sys.exit(1)
    
    # Test basic pytorch3d functionality
    try:
        from pytorch3d.transforms import quaternion_to_matrix
        from pytorch3d.structures import Meshes
        print("✓ pytorch3d transforms imported successfully")
        print("✓ pytorch3d structures imported successfully")
    except ImportError as e:
        print(f"✗ pytorch3d modules import failed: {e}")
        sys.exit(1)
    
    # Test a simple operation
    try:
        import torch
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mat = quaternion_to_matrix(quat)
        print(f"✓ pytorch3d quaternion conversion test passed")
    except Exception as e:
        print(f"✗ pytorch3d operation test failed: {e}")
        sys.exit(1)
    
    print("=" * 50)
    print("All checks passed! pytorch3d is ready to use.")
    print("=" * 50)
    return True

if __name__ == "__main__":
    verify_pytorch3d()

