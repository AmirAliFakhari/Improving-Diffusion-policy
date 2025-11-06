# Quick Start Guide - Diffusion Policy with PyTorch3D

## ✅ Installation Status

**pytorch3d has been successfully installed and is ready to use!**

- **Installation Method**: Built from source
- **Version**: 0.7.8
- **Compatible with**: PyTorch 2.5.1, CUDA 12.1

## 🧪 Verify Installation

Run the verification script to ensure everything is working:

```bash
conda activate robodiff
python verify_pytorch3d.py
```

Expected output:
```
==================================================
PyTorch3D Installation Verification
==================================================
✓ PyTorch version: 2.5.1+cu121
✓ CUDA available: True
✓ CUDA version: 12.1
✓ pytorch3d version: 0.7.8
✓ pytorch3d transforms imported successfully
✓ pytorch3d structures imported successfully
✓ pytorch3d quaternion conversion test passed
==================================================
All checks passed! pytorch3d is ready to use.
==================================================
```

## 🧪 Test with Diffusion Policy Components

Run the comprehensive test:

```bash
conda activate robodiff
python test_rotation_transformer.py
```

This will test:
- ✓ pytorch3d import
- ✓ RotationTransformer functionality
- ✓ Various rotation representations (axis_angle, quaternion, rotation_6d, matrix)
- ✓ NumPy and PyTorch tensor handling
- ✓ CUDA support (if available)

## 🚀 Start Training

Now you can proceed with training your diffusion policy:

```bash
conda activate robodiff

# For Push-T task with CNN
python train.py --config-dir=. --config-name=image_pusht_diffusion_policy_cnn.yaml training.seed=42 training.device=cuda:0

# Or use your custom config
python train.py --config-dir=. --config-name=<your_config>.yaml
```

## 📋 Environment Info

Your current environment setup:
- **Environment name**: robodiff
- **Python**: 3.9
- **PyTorch**: 2.5.1+cu121
- **CUDA**: 12.1
- **pytorch3d**: 0.7.8

## 🐛 Troubleshooting

If you encounter any issues:

1. **Import errors**: Make sure conda environment is activated
   ```bash
   conda activate robodiff
   which python  # Should be: /home/mjm/.conda/envs/robodiff/bin/python
   ```

2. **CUDA errors**: Verify CUDA is available
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **Reinstall pytorch3d**: See [PYTORCH3D_INSTALLATION.md](PYTORCH3D_INSTALLATION.md)

## 📚 Additional Resources

- **Full installation details**: [PYTORCH3D_INSTALLATION.md](PYTORCH3D_INSTALLATION.md)
- **Original README**: [README.md](README.md)
- **pytorch3d documentation**: https://pytorch3d.org/

## 🎯 Next Steps

1. ✅ pytorch3d is installed
2. ✅ Verification scripts created
3. 🎯 Download training data (if not already done)
4. 🎯 Run training

For training data download, see the "Download Training Data" section in README.md.

---

**Status**: Ready to train! 🚀

