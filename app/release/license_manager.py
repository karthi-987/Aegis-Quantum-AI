"""
License Manager for Aegis Quantum AI v1.0.

Bundles MIT License text, third-party software attributions, and generates NOTICE files.
"""

import os
from typing import Dict, Any, List, Optional


class LicenseManager:
    """Manages licensing compliance and third-party attribution notices."""

    MIT_LICENSE_TEXT = """MIT License

Copyright (c) 2026 Aegis Quantum AI Research Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

    THIRD_PARTY_NOTICES = """========================================================================
Aegis Quantum AI Third-Party Software Notices
========================================================================

This application incorporates open-source components under their respective licenses:

1. PyTorch (BSD-style License)
   Copyright (c) Facebook, Inc. and its affiliates.
2. PennyLane (Apache License 2.0)
   Copyright (c) Xanadu Quantum Technologies Inc.
3. PySide6 (LGPL v3 / Commercial)
   Copyright (c) The Qt Company Ltd.
4. SHAP (MIT License)
   Copyright (c) Scott Lundberg.
5. LIME (BSD 2-Clause License)
   Copyright (c) Marco Tulio Ribeiro.
6. NumPy (BSD 3-Clause License)
   Copyright (c) NumPy Developers.
7. scikit-learn (BSD 3-Clause License)
   Copyright (c) scikit-learn developers.
8. Matplotlib (PSF / BSD License)
   Copyright (c) Matplotlib Development Team.
"""

    @classmethod
    def generate_license_file(cls, output_path: str) -> str:
        """Generates root LICENSE file."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(cls.MIT_LICENSE_TEXT)
        return output_path

    @classmethod
    def generate_notice_file(cls, output_path: str) -> str:
        """Generates root NOTICE file detailing third-party library attributions."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(cls.THIRD_PARTY_NOTICES)
        return output_path
