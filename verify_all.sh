#!/bin/bash
# Comprehensive verification script for pytorch3d installation

echo "============================================================"
echo "   Diffusion Policy - PyTorch3D Verification Suite"
echo "============================================================"
echo ""

# Check if conda environment exists
if ! conda env list | grep -q "robodiff"; then
    echo "❌ Error: 'robodiff' conda environment not found"
    exit 1
fi

echo "✓ Conda environment 'robodiff' exists"
echo ""

# Activate conda and run Python verification
echo "Running Python verification..."
echo "------------------------------------------------------------"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate robodiff

# Run basic verification
python verify_pytorch3d.py
VERIFY_EXIT=$?

echo ""
echo "------------------------------------------------------------"
echo ""

# Run comprehensive test
if [ $VERIFY_EXIT -eq 0 ]; then
    echo "Running comprehensive rotation transformer test..."
    echo "------------------------------------------------------------"
    python test_rotation_transformer.py
    TEST_EXIT=$?
    echo ""
    echo "------------------------------------------------------------"
else
    echo "⚠ Basic verification failed, skipping comprehensive test"
    TEST_EXIT=1
fi

echo ""
echo "============================================================"
echo "                    SUMMARY"
echo "============================================================"

if [ $VERIFY_EXIT -eq 0 ] && [ $TEST_EXIT -eq 0 ]; then
    echo "✅ ALL TESTS PASSED!"
    echo ""
    echo "Your environment is ready for training."
    echo ""
    echo "To start training, run:"
    echo "  conda activate robodiff"
    echo "  python train.py --config-dir=. --config-name=<your_config>.yaml"
    echo ""
    echo "For more information, see QUICKSTART.md"
    exit 0
else
    echo "❌ SOME TESTS FAILED"
    echo ""
    echo "Please check the error messages above."
    echo "For help, see PYTORCH3D_INSTALLATION.md"
    exit 1
fi

