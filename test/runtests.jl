include("test_progress.jl")
println(stderr, "TEST_IMPORTS_START"); flush(stderr)

using CausalTargeted
import CausalDynamics
using CausalDynamics:
    identify, TotalEffectQuery, TemporalEffectQuery, InterventionalPolicyQuery,
    TemporalDAGSpec, LaggedEdge,
    unroll_temporal_dag, DiscreteTimeCDM, intervention_value, panel_column_name,
    simulate, do_sequence
using DataFrames
using CategoricalArrays
using Dates
using Graphs
using Random
using StableRNGs
using Statistics
using Test
import CausalMediation  # load weakdep / extension without clashing CT façade exports
const _HAS_CAUSAL_MEDIATION = true

const _HAS_PANEL_API = isdefined(CausalDynamics, :simulate_panel)

const _UNIT_STRESS = get(ENV, "UNIT_STRESS", get(ENV, "CT_UNIT_STRESS", "")) == "1"
const _TEST_GROUP = lowercase(strip(get(ENV, "CAUSALTARGETED_TEST_GROUP", "all")))
_TEST_GROUP in ("all", "core", "extended") || error(
    "Unknown CAUSALTARGETED_TEST_GROUP=$(repr(_TEST_GROUP)); expected \"all\", \"core\", or \"extended\"."
)
const _RUN_CORE = _TEST_GROUP in ("all", "core")
const _RUN_EXTENDED = _TEST_GROUP in ("all", "extended")

# Keep the core test group free of optional learner backends. The extended
# group below retains their integration coverage.
if _RUN_EXTENDED
    @eval using EvoTrees
    @eval using MLJ
    @eval using MLJLinearModels
    @eval using MLJDecisionTreeInterface
    @eval using MLJXGBoostInterface
end

println(stderr, "TEST_IMPORTS_DONE (group=$(_TEST_GROUP))"); flush(stderr)

@testset "CausalTargeted" begin
    if _TEST_GROUP == "core"
        @testset "Optional learner backends remain unloaded" begin
            for extension in (
                :CausalTargetedEvoTreesExt,
                :CausalTargetedMLJDecisionTreeExt,
                :CausalTargetedMLJExt,
                :CausalTargetedMLJFluxExt,
                :CausalTargetedMLJXGBoostExt,
            )
                @test Base.get_extension(CausalTargeted, extension) === nothing
            end
        end
    end
    if _RUN_CORE
        @include_test "test_test_progress.jl"
        @include_test "test_project_sources.jl"
        if get(ENV, "UNIT_STRESS", "0") == "1" || get(ENV, "CI", "false") == "true"
            @include_test "test_aqua.jl"
        else
            @info "Skipping Aqua.jl checks (set UNIT_STRESS=1 or CI=true)"
        end
    end
    if _RUN_EXTENDED
        @include_test "test_bayesian_gcomp.jl"
        @include_test "test_bayesian_learner.jl"
        @include_test "test_bayesian_cluster_gaussian.jl"
        @include_test "test_bayesian_cluster_gcomp.jl"
        @include_test "test_bayesian_cluster_logistic.jl"
        @include_test "test_bayesian_cluster_count.jl"
        @include_test "test_bayesian_cluster_hurdle_offset.jl"
    end
    @include_test "test_covariate_schema.jl"
    if _RUN_CORE
        @include_test "test_missing_data.jl"
        @include_test "test_ppi_engine.jl"
        @include_test "test_ppi_dr.jl"
        @include_test "test_ppi_inference.jl"
        @include_test "test_ppi_validation.jl"
        @include_test "test_ppi_transitions.jl"
        @include_test "test_ppi_bridge.jl"
        @include_test "test_missingness_edge_cases.jl"
        if _UNIT_STRESS
            @include_test "test_missing_strategies_matrix.jl"
        else
            @info "Skipping missing strategy matrix (set UNIT_STRESS=1)"
        end
        @include_test "test_posterior_imputation.jl"
        @include_test "test_inference_utilities.jl"
        @include_test "test_classifier_orientation.jl"
        @include_test "test_continuous_inference_contracts.jl"
        @include_test "test_feasible_additive_shift.jl"
        @include_test "test_proportional_headroom.jl"
        @include_test "test_exponential_tilt.jl"
        @include_test "test_lmtp_targeting_contract.jl"
        @include_test "test_discrete_targeting_contract.jl"
        @include_test "test_lmtp_grid_contract.jl"
        @include_test "test_lmtp_execution_options.jl"
        @include_test "test_two_part_truncation_contract.jl"
        @include_test "test_bootstrap_source_groups.jl"
        @include_test "test_spatial.jl"
        @include_test "test_did_covariance.jl"
        @include_test "test_did_transport_dr.jl"
        @include_test "test_did_single_unit.jl"
        @include_test "test_sensitivity_bounds.jl"
        @include_test "test_iv_frontdoor.jl"
        @include_test "test_proximal.jl"
        @include_test "test_path_bridge_and_interference.jl"
        @include_test "test_gcomp_inference.jl"
        @include_test "test_cluster_inference.jl"
        @include_test "test_cluster_permutation.jl"
        @include_test "test_longitudinal_inference.jl"
        @include_test "test_core.jl"
        @include_test "test_parametric_gcomp.jl"
        @include_test "test_nnloglik.jl"
        @include_test "test_nnls_risk_guard.jl"
        @include_test "test_metalearners.jl"
        @include_test "test_multinomial_sl.jl"
        @include_test "test_discrete_lmtp.jl"
        @include_test "test_family_outcome.jl"
        @include_test "test_estimation_plan_bridge.jl"
        @include_test "test_selection_transition_bridge.jl"
        @include_test "test_panel_path.jl"
        @include_test "test_two_part_lmtp.jl"
        @include_test "test_count_lmtp.jl"
        @include_test "test_bootstrap_lmtp.jl"
        @include_test "test_v010_inference_gating.jl"
        @include_test "test_v010_bayesian_and_bridges.jl"
        @include_test "test_v0910_remaining_gaps.jl"
        @include_test "test_issue56_bayesian_contrasts.jl"
        @include_test "test_issue39_rollout_bridge.jl"
        @include_test "test_issue54_hazard_rebound.jl"
        @include_test "test_issue55_bivariate_cluster.jl"
    end
    if _RUN_EXTENDED
        @include_test "test_rxinfer_load.jl"
        @include_test "test_logistic_engine.jl"
        @include_test "test_bayesian_logistic.jl"
        @include_test "test_bayesian_policy_support.jl"
        @include_test "test_policy_endpoint_mc.jl"
        @include_test "test_logistic_quadrature.jl"
        @include_test "test_logistic_tails.jl"
        @include_test "test_policy_calibration_reference.jl"
        @include_test "test_policy_calibration_support.jl"
        @include_test "test_policy_prior_factorial_support.jl"
        @include_test "test_logistic_unloaded.jl"
        @include_test "test_repeated_outcome_msm.jl"
        @include_test "test_parametric_msm.jl"
        @include_test "test_mediation.jl"
        @include_test "test_sequential.jl"
        @include_test "test_sequential_lmtp_se.jl"
        @include_test "test_semantic_provenance.jl"
        @include_test "test_survival.jl"
        @include_test "test_survival_lmtp_eif.jl"
        @include_test "test_transport_decision.jl"
        @include_test "test_recovery.jl"
        @include_test "test_capabilities.jl"
        @include_test "test_mlj_ext.jl"
        @include_test "test_tree_learners.jl"
        @include_test "test_hurdle_ci.jl"
        # MixedModels extension (optional parametric LMM / NB2 / mixed g-computation).
        using FastGaussQuadrature, NLopt, SpecialFunctions, MixedModels, QuadGK
        @test Base.get_extension(CausalTargeted, :CausalTargetedMixedModelsExt) !== nothing
        @include_test "test_mixedmodels.jl"
        @include_test "test_parametric_gcomp_mixed.jl"
        @include_test "test_profiled_nb2.jl"
        @include_test "test_mmrm.jl"
    end
end

# Importing CairoMakie from inside the compiled outer testset can expose new
# Makie bindings at an older world age on Julia 1.13. Keep the optional façade
# assertion and backend import at true top level, followed by the plotting tests.
if _RUN_EXTENDED
    @include_test "test_mtp_plotting.jl"
    @include_test "test_mtp_unavailable_intervals.jl"
end
