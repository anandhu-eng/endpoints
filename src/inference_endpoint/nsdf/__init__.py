# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NSDF recorded-strain workload: closed-loop scans against an NSDF endpoint.

``dataset_manager.factory`` builds ``nsdf.dataset.NSDFScanDataset``, and that
module subclasses ``dataset_manager.dataset.Dataset``. Importing the
``dataset_manager`` package here first fixes the import order so either side
can be imported first without a circular-import error.
"""

import inference_endpoint.dataset_manager  # noqa: F401  # import order, see above
