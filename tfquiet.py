"""
tfquiet.py
Silencia los logs ruidosos de TensorFlow / oneDNN / absl / aviso de GPU.
IMPORTAR COMO PRIMER IMPORT, antes de keras o tensorflow:
    import tfquiet  # noqa
    import keras
"""
import os
# deben fijarse ANTES de importar tensorflow
for _k, _v in {
    "TF_CPP_MIN_LOG_LEVEL": "3",     # oculta INFO/WARNING del runtime C++
    "TF_ENABLE_ONEDNN_OPTS": "0",    # quita el mensaje "oneDNN custom operations are on"
    "GRPC_VERBOSITY": "ERROR",
    "GLOG_minloglevel": "3",         # quita "before absl::InitializeLog()"
    "KMP_WARNINGS": "0",
}.items():
    os.environ.setdefault(_k, _v)

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)   # quita el WARNING de GPU
try:
    from absl import logging as _absl_logging
    _absl_logging.set_verbosity(_absl_logging.ERROR)
except Exception:
    pass
