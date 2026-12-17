"""Core quantitative research engine: operators, AST guardrails, DSL compiler, evaluator, backtester."""

from .ast_guard import ASTGuard, ASTGuardConfig, GuardResult
from .dsl_parser import evaluate_dsl, evaluate_factor_batch
from .seed_factors import SEED_FACTORS, SeedFactor

__all__ = [
    "ASTGuard",
    "ASTGuardConfig",
    "GuardResult",
    "SEED_FACTORS",
    "SeedFactor",
    "evaluate_dsl",
    "evaluate_factor_batch",
]
