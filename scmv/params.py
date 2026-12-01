"""Public parameters ``pp`` of SCMV-PRF (scheme doc §1.3, Algorithm 1 ``Setup``).

All derived quantities and every check of Algorithm 1 live here, so that the
scheme document and the code share a single source of truth.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

P = 2147483647  # field modulus p = 2^31 - 1 (Mersenne prime)
TOKEN_BYTES = 32


@dataclass(frozen=True)
class CodebookParams:
    """Codebook generation (scheme doc §3.1).

    seed   ``"keyed"``  -> training randomness xi_cb is derived from msk (default);
           ``"public"`` -> randomness derived from the public digest only (ablation).
    noise  lambda of the keyed light perturbation omega' = omega + lambda*sigma*z.
           ``0`` disables the perturbation (reproduces the 2026-11 experiment instances).
    """
    seed: str = "keyed"
    noise: float = 0.1
    max_iter: int = 40
    n_init: int = 1
    algorithm: str = "keyed-kmeans++/Lloyd-float64-v1"

    def __post_init__(self):
        if self.seed not in ("keyed", "public"):
            raise ValueError("codebook.seed must be 'keyed' or 'public'")
        if self.noise < 0:
            raise ValueError("codebook.noise must be >= 0")
        if self.n_init != 1:
            raise ValueError("only n_init=1 is implemented")


@dataclass(frozen=True)
class SchemeParams:
    """Scheme parameters. Only the free parameters are stored; the rest is derived."""
    N: int                      # database size
    d: int                      # vector dimension
    k: int = 10                 # returned Top-k
    g: int = 8                  # number of subspace segments
    a: int = 50                 # centers per half-segment
    t: int = 25                 # probed cells per segment
    B: int = 500                # candidate budget for re-ranking
    Delta: int = 8192           # quantisation scale
    b: int = 41                 # EMVP block length
    s: int = 0                  # EMVP block count (0 -> derived as the smallest s with n=b*s large enough)
    e: int = 1                  # public EDB version
    lam: int = 128              # target security parameter for the dual-code slack check
    codebook: CodebookParams = field(default_factory=CodebookParams)

    # ---------- derived quantities ----------
    @property
    def p(self) -> int:
        return P

    @property
    def h(self) -> int:          # half-segment width
        return self.d // (2 * self.g)

    @property
    def H(self) -> int:          # number of center rows, H = 2ga
        return 2 * self.g * self.a

    @property
    def cells(self) -> int:      # IMI cells per segment, a^2
        return self.a * self.a

    @property
    def ell(self) -> int:        # record length, d + 1
        return self.d + 1

    @property
    def kappa(self) -> int:      # secret code dimension (= ell in all instances)
        return self.ell

    @property
    def slack_min(self) -> int:  # ceil(lambda / log2 p)
        return math.ceil(self.lam / math.log2(P))

    @property
    def n_blocks(self) -> int:
        if self.s:
            return self.s
        need = self.kappa + self.ell + self.slack_min
        return -(-need // self.b)

    @property
    def n(self) -> int:          # code length n = b*s
        return self.b * self.n_blocks

    @property
    def rows(self) -> int:       # rows of P / Phat
        return self.H + self.N

    # ---------- no-wrap bounds (scheme doc §3.2) ----------
    @property
    def coord_bound(self) -> int:
        """Upper bound on ||xbar|| for a quantised unit vector: Delta + sqrt(d)/2."""
        return self.Delta + math.ceil(math.sqrt(self.d) / 2)

    @property
    def data_score_bound(self) -> int:
        return self.coord_bound ** 2

    def center_score_bound(self, center_norm: float | None = None) -> int:
        """|gamma| <= 2||w||*||q|| + ||w||^2; default assumes ||w|| <= coord_bound."""
        r = self.coord_bound
        w = r if center_norm is None else int(math.ceil(center_norm))
        return 2 * w * r + w * w

    # ---------- Algorithm 1 checks ----------
    def validate(self) -> "SchemeParams":
        errors = []
        if self.d % (2 * self.g):
            errors.append("2g must divide d")
        if not 1 <= self.t <= self.cells:
            errors.append("need 1 <= t <= a^2")
        if not 1 <= self.k <= self.B <= self.N:
            errors.append("need 1 <= k <= B <= N")
        if self.a > 65535 or self.cells > 65535:
            errors.append("cell ids are stored as uint16; need a^2 <= 65535")
        if self.g > 255:
            errors.append("votes are stored as uint8/uint16; need g <= 255")
        if self.n - self.kappa - self.ell < self.slack_min:
            errors.append(f"dual-code slack n-kappa-ell={self.n - self.kappa - self.ell} < {self.slack_min}")
        if self.Delta + 1 > 32767:
            errors.append("quantised coordinates are stored as int16; need Delta < 32767")
        if self.center_score_bound() >= P // 2 or self.data_score_bound >= P // 2:
            errors.append("no-wrap bound violated: reduce Delta")
        if self.N >= 2 ** 32:
            errors.append("record ids are uint32")
        if errors:
            raise ValueError("invalid SCMV parameters: " + "; ".join(errors))
        return self

    # ---------- (de)serialisation ----------
    def to_dict(self) -> dict:
        out = asdict(self)
        out.update(h=self.h, H=self.H, ell=self.ell, kappa=self.kappa, n=self.n, s=self.n_blocks,
                   p=P, cells=self.cells)
        return out

    @classmethod
    def from_dict(cls, obj: dict) -> "SchemeParams":
        free = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in obj.items() if k in free and k != "codebook"}
        cb = CodebookParams(**obj.get("codebook", {}))
        params = cls(codebook=cb, **kw)
        # Derived values given in the file must agree with the derivation.
        for key in ("h", "H", "ell", "kappa", "n"):
            if key in obj and obj[key] != getattr(params, key):
                raise ValueError(f"config {key}={obj[key]} disagrees with derived {getattr(params, key)}")
        return params.validate()

    def with_(self, **kw) -> "SchemeParams":
        return replace(self, **kw).validate()


def load_config(path: str | Path) -> tuple[SchemeParams, dict]:
    """Load ``configs/*.json``: returns (scheme params, the full config dict)."""
    cfg = json.loads(Path(path).read_text(encoding="utf8"))
    return SchemeParams.from_dict(cfg["scheme"]), cfg
