# Core-only test entry point: runs with ONLY hard `[deps]` + `Test` and no
# weakdep extensions loaded.

include("test_progress.jl")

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

const _HAS_PANEL_API = isdefined(CausalDynamics, :simulate_panel)
const _UNIT_STRESS = false

@testset "CausalTargeted (core-only, extensions unloaded)" begin
    @testset "All optional extensions remain unloaded" begin
        for ext in (
            :CausalTargetedCausalMediationExt,
            :CausalTargetedEvoTreesExt,
            :CausalTargetedMLJDecisionTreeExt,
            :CausalTargetedMLJExt,
            :CausalTargetedMLJFluxExt,
            :CausalTargetedMLJXGBoostExt,
            :CausalTargetedMakieExt,
            :CausalTargetedMixedModelsExt,
            :CausalTargetedPSISExt,
            :CausalTargetedRxInferExt,
        )
            @test Base.get_extension(CausalTargeted, ext) === nothing
        end
    end

    @include_test "test_project_sources.jl"
    @include_test "test_bayesian_gcomp.jl"
    @include_test "test_bayesian_learner.jl"
    @include_test "test_bayesian_cluster_gaussian.jl"
    @include_test "test_bayesian_cluster_gcomp.jl"
    @include_test "test_missing_data.jl"
    @include_test "test_ppi_engine.jl"
    @include_test "test_ppi_dr.jl"
    @include_test "test_ppi_inference.jl"
    @include_test "test_ppi_validation.jl"
    @include_test "test_ppi_bridge.jl"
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
    @include_test "test_spatial.jl"
    @include_test "test_bootstrap_source_groups.jl"
    @include_test "test_did_unavailable_covariance.jl"
    @include_test "test_did_covariance.jl"
    @include_test "test_gcomp_inference.jl"
    @include_test "test_cluster_inference.jl"
    @include_test "test_longitudinal_inference.jl"
    @include_test "test_nnloglik.jl"
    @include_test "test_nnls_risk_guard.jl"
    @include_test "test_metalearners.jl"
    @include_test "test_multinomial_sl.jl"
    @include_test "test_discrete_lmtp.jl"
    @include_test "test_family_outcome.jl"
    @include_test "test_estimation_plan_bridge.jl"
    @include_test "test_panel_path.jl"
    @include_test "test_two_part_lmtp.jl"
    @include_test "test_count_lmtp.jl"
    @include_test "test_bootstrap_lmtp.jl"
    @include_test "test_repeated_outcome_msm.jl"
    @include_test "test_parametric_msm.jl"
    @include_test "test_sequential.jl"
    @include_test "test_semantic_provenance.jl"
    @include_test "test_survival.jl"
    @include_test "test_transport_decision.jl"
    @include_test "test_hurdle_ci.jl"
end
