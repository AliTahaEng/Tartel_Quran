#!/usr/bin/env python3
"""
Simple validation script for Tartel training infrastructure.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_imports():
    """Test that all training modules can be imported."""
    print("Testing training module imports...")

    try:
        # Test config import
        from tartel.training.config import TartelTrainingConfig, load_config
        print("✓ Config module imported successfully")

        # Test data import
        from tartel.training.data import TartelDataset, create_dataloaders
        print("✓ Data module imported successfully")

        # Test model import
        from tartel.training.model import TartelModel, create_model
        print("✓ Model module imported successfully")

        # Test trainer import
        from tartel.training.trainer import TartelTrainer
        print("✓ Trainer module imported successfully")

        print("\n🎉 All training modules imported successfully!")
        return True

    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

def test_config_loading():
    """Test configuration loading."""
    print("\nTesting configuration loading...")

    try:
        from tartel.training.config import load_config

        config_path = Path("config/espnet2/train.yaml")
        if config_path.exists():
            config = load_config(str(config_path))
            print("✓ Configuration loaded successfully")
            print(f"  - Model: {config.model.name}")
            print(f"  - Training stages: {list(config.training.stages.keys())}")
            return True
        else:
            print("⚠️  Configuration file not found, skipping test")
            return True

    except Exception as e:
        print(f"❌ Config loading failed: {e}")
        return False

def test_model_creation():
    """Test model creation."""
    print("\nTesting model creation...")

    try:
        from tartel.training.config import TartelTrainingConfig
        from tartel.training.model import create_model

        # Create default config
        config = TartelTrainingConfig()
        model = create_model(config.model)
        print("✓ Model created successfully")
        print(f"  - Parameters: {model.count_parameters()}")
        return True

    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False

def main():
    """Run all validation tests."""
    print("🔍 Validating Tartel Training Infrastructure")
    print("=" * 50)

    # Change to project root
    os.chdir(Path(__file__).parent)

    tests = [
        test_imports,
        test_config_loading,
        test_model_creation
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1

    print("\n" + "=" * 50)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All validation tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())