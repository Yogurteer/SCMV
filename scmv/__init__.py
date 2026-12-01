"""SCMV-PRF: subspace-collision encrypted vector search with EMVP and row-wise PRF masks.

Module map (scheme doc section -> module):
    §1.3 parameters, Algorithm 1 Setup ........ scmv.params
    §3 primitives (KDF, PRG, field) ........... scmv.primitives
    §3.1 codebook, §3.4 sort (1) .............. scmv.codebook
    §3.2 EMVP + PRF row masks ................. scmv.emvp
    §3.3 PRF-IMI, §3.5 tokens, §3.6 sort (2) .. scmv.index
    §2.1 Algorithm 2 Build .................... scmv.edb
    Algorithms 3/4 (server side) .............. scmv.server
    Algorithms 0/3/4 (client side), §7 ........ scmv.client
    message formats ........................... scmv.wire
    plaintext same-flow / ground truth ........ scmv.reference
"""
from .params import P, CodebookParams, SchemeParams, load_config

__version__ = "1.1.0"
__all__ = ["P", "CodebookParams", "SchemeParams", "load_config", "__version__"]
