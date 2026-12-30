#!/bin/bash
# Verification script for ChaosBF environment setup
cd "$(dirname "$0")" || exit 1

echo "=========================================="
echo "ChaosBF Environment Verification"
echo "=========================================="
echo ""

# Check Python
echo "Checking Python..."
python3 --version
if [ $? -ne 0 ]; then
    echo "❌ Python 3 not found"
    exit 1
fi
echo "✓ Python 3 found"
echo ""

# Check Python dependencies
echo "Checking Python dependencies..."
python3 -c "import numpy; print(f'  numpy {numpy.__version__}')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ numpy not installed. Run: pip install -r requirements.txt"
    exit 1
fi

python3 -c "import matplotlib; print(f'  matplotlib {matplotlib.__version__}')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ matplotlib not installed. Run: pip install -r requirements.txt"
    exit 1
fi
echo "✓ Python dependencies installed"
echo ""

# Check Rust
echo "Checking Rust..."
RUSTC_VERSION=$(rustc --version 2>/dev/null)
if [ $? -ne 0 ]; then
    echo "❌ Rust not found. Install from: https://rustup.rs"
    exit 1
fi
echo "  $RUSTC_VERSION"

CARGO_VERSION=$(cargo --version 2>/dev/null)
if [ $? -ne 0 ]; then
    echo "❌ Cargo not found"
    exit 1
fi
echo "  $CARGO_VERSION"

# Check for expected Rust version
if [[ "$RUSTC_VERSION" == *"1.90.0"* ]]; then
    echo "✓ Correct Rust version (1.90.0)"
else
    echo "❌ Expected Rust 1.90.0, but found: $RUSTC_VERSION"
    exit 1
fi
echo ""

echo "Checking browser WASM build and test prerequisites..."
if ! rustup target list --installed | grep -qx wasm32-unknown-unknown; then
    echo "❌ Run rustup target add wasm32-unknown-unknown"
    exit 1
fi
if ! node --version; then
    echo "❌ Install Node.js to check the rebuilt and shipped modules."
    exit 1
fi
echo ""

# Test ChaosBF
echo "Testing ChaosBF interpreter..."
TEST_OUTPUT=$(python3 chaosbf/src/chaosbf_v3.py "++." --seed 0 --energy 10 --steps 3 2>&1)
if [ $? -eq 0 ]; then
    echo "✓ ChaosBF interpreter working"
else
    echo "❌ ChaosBF interpreter test failed"
    echo "$TEST_OUTPUT"
    exit 1
fi
echo ""

echo "=========================================="
echo "✓ Environment verification complete!"
echo "=========================================="
echo ""
echo "Python smoke test and WASM prerequisite checks passed."
