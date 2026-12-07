using CausalDynamics
using CausalDynamics:
    SelectionSpec, SelectionCertificate, certify_selection,
    TransitionPanelSpec, build_transition_rows, transition_adjustment_columns,
    TemporalDAGSpec, TemporalNodeSpec, FromOnsetSupport, LaggedEdge,
    unroll_temporal_dag, TemporalEffectQuery
using CausalTargeted
using DataFrames
using Graphs
using LinearAlgebra: I
using StableRNGs
using Statistics
using Test

@testset "SelectionCertificate → IPSW bridge (#1)" begin
    @testset "non-recoverable SelectionCertificate is rejected" begin
        g = DiGraph(3)
        add_edge!(g, 1, 2)  # A -> Y
        add_edge!(g, 1, 3)  # A -> S
        add_edge!(g, 2, 3)  # Y -> S
        names = Dict(1 => :A, 2 => :Y, 3 => :S)
        cert_bad = certify_selection(g, names, :A, :Y, [:S])
        @test !cert_bad.recoverable
        @test cert_bad.status === :selection_biased

        spec = TemporalDAGSpec([:A, :Y], [(:A, :Y, 0)])
        u = unroll_temporal_dag(spec, 2)
        q = TemporalEffectQuery(:A, :Y, 1, 1)
        cols = [:A, :Y]

        err1 = try
            plan_targeted_estimation(u, q, cols; selection_certificate = cert_bad)
            nothing
        catch e
            e
        end
        @test err1 isa ArgumentError
        @test occursin("not recoverable", sprint(showerror, err1))

        @test_throws ArgumentError plan_selection_estimation(u, q, cols, cert_bad)
        @test_throws ArgumentError plan_selection_estimation(:A, :Y, cols, cert_bad)

        # Even a manually constructed EstimationPlan carrying a non-recoverable certificate is refused.
        manual_plan = CausalTargeted.EstimationPlan(
            :discrete_lmtp, :A, :Y, Symbol[], q,
            true, :backdoor, Symbol[], Symbol[];
            handle_missing = :ipcw,
            weight_truncation = false,
            selection_certificate = cert_bad,
        )
        df_dummy = DataFrame(A = ["0", "1", "0", "1"], Y = [0.0, 1.0, 0.2, 1.2])
        @test_throws ArgumentError run_estimation_plan(
            df_dummy, manual_plan; arm_hi = "1", arm_ref = "0", levels = ["0", "1"],
        )
    end

    @testset "recoverable SelectionCertificate propagates IPCW + covariates + analytic EIF SE" begin
        # DAG: W -> A, W -> Y, A -> Y, A -> S, W -> S (recoverable given (A, W))
        g = DiGraph(4)
        add_edge!(g, 3, 1)  # W -> A
        add_edge!(g, 3, 2)  # W -> Y
        add_edge!(g, 1, 2)  # A -> Y
        add_edge!(g, 1, 4)  # A -> S
        add_edge!(g, 3, 4)  # W -> S
        names = Dict(1 => :A, 2 => :Y, 3 => :W, 4 => :S)

        cert_ok = certify_selection(g, names, :A, :Y, SelectionSpec(:S); adjustment = [:W])
        @test cert_ok.recoverable
        @test cert_ok.status === :recoverable_adjusted
        @test cert_ok.adjustment_set == [:W]

        rng = StableRNG(202612)
        n = 320
        W = randn(rng, n)
        p_a = 1.0 ./ (1.0 .+ exp.(-0.6 .* W))
        A_num = Int.(rand(rng, n) .< p_a)
        A = string.(A_num)
        y_true = 1.0 .+ 1.2 .* A_num .+ 0.8 .* W .+ 0.3 .* randn(rng, n)
        p_obs = 1.0 ./ (1.0 .+ exp.(-(-0.2 .+ 1.1 .* W .+ 0.5 .* A_num)))
        obs = rand(rng, n) .< p_obs
        Y = Vector{Union{Float64, Missing}}(undef, n)
        for i in 1:n
            Y[i] = obs[i] ? y_true[i] : missing
        end
        df = DataFrame(W = W, A = A, Y = Y)

        # Temporal planner path: selection covariate W comes from SelectionCertificate even if unrolling omits W.
        spec = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(:A; temporal_support = FromOnsetSupport(0)),
                TemporalNodeSpec(:Y; temporal_support = FromOnsetSupport(0)),
            ],
            edges = [LaggedEdge(:A, :Y, 0)],
        )
        u = unroll_temporal_dag(spec, 2)
        q = TemporalEffectQuery(:A, :Y, 1, 1)

        plan = plan_targeted_estimation(
            u, q, propertynames(df);
            data = df,
            min_n = 20,
            selection_certificate = cert_ok,
        )
        @test plan.handle_missing === :ipcw
        @test plan.weight_truncation === false
        @test plan.selection_certificate === cert_ok
        @test :W in plan.baseline
        @test :W in plan.adjustment_columns

        res = run_estimation_plan(
            df, plan;
            arm_hi = "1",
            arm_ref = "0",
            levels = ["0", "1"],
            folds = 3,
            learners_outcome = (:glm, :mean),
            rng = StableRNG(11),
        )
        @test isfinite(res.estimate)
        @test abs(res.estimate - 1.2) < 0.35
        @test res.inference_status === :available
        @test isfinite(res.se) && res.se > 0
        @test isfinite(res.lower) && isfinite(res.upper) && res.lower < res.upper
        @test all(isfinite, res.ic)
        @test res.hi.missingness.strategy === :ipcw
        @test res.ref.missingness.strategy === :ipcw
        @test res.selection_recoverable === true
        @test res.selection_status === :recoverable_adjusted
        @test res.handle_missing === :ipcw

        # Static/point-treatment plan_selection_estimation helper
        static_plan = plan_selection_estimation(
            :A, :Y, propertynames(df), cert_ok;
            data = df, min_n = 20,
        )
        @test static_plan.engine === :discrete_lmtp
        @test static_plan.handle_missing === :ipcw
        @test static_plan.weight_truncation === false
        @test static_plan.baseline == [:W]

        static_res = run_estimation_plan(
            df, static_plan;
            arm_hi = "1",
            arm_ref = "0",
            levels = ["0", "1"],
            folds = 3,
            learners_outcome = (:glm, :mean),
            rng = StableRNG(11),
        )
        @test static_res.estimate ≈ res.estimate
        @test static_res.se ≈ res.se
        @test static_res.inference_status === :available

        # Recoverable unadjusted certificate (no covariates required)
        g_unadj = DiGraph(3)
        add_edge!(g_unadj, 1, 2)  # A -> Y
        add_edge!(g_unadj, 1, 3)  # A -> S
        cert_unadj = certify_selection(g_unadj, Dict(1 => :A, 2 => :Y, 3 => :S), :A, :Y, [:S])
        @test cert_unadj.recoverable
        @test cert_unadj.status === :recoverable_unadjusted

        df_unadj = DataFrame(A = A, Y = Y)
        unadj_plan = plan_selection_estimation(:A, :Y, propertynames(df_unadj), cert_unadj; data = df_unadj)
        @test isempty(unadj_plan.baseline)
        @test unadj_plan.handle_missing === :ipcw
        @test unadj_plan.weight_truncation === false
        unadj_res = run_estimation_plan(
            df_unadj, unadj_plan;
            arm_hi = "1", arm_ref = "0", levels = ["0", "1"],
            folds = 2, learners_outcome = (:glm, :mean), rng = StableRNG(12),
        )
        @test isfinite(unadj_res.estimate)
        @test unadj_res.inference_status === :available
        @test isfinite(unadj_res.se) && unadj_res.se > 0
    end
end

@testset "Δt-aware TransitionPanelSpec bridge (#2)" begin
    # Irregular longitudinal panel with custom id_col = :mouse_id and time_col = :visit
    rng = StableRNG(202613)
    rows = NamedTuple[]
    n_mice = 24
    for m in 1:n_mice
        arm = m <= 12 ? "R" : "SS"
        arm_num = arm == "SS" ? 1.0 : 0.0
        # Irregular visit schedules; mouse 1 has an extra large gap (> 4) that gets skipped
        visits = m == 1 ? [1, 2, 4, 10] : (isodd(m) ? [1, 2, 4, 7] : [1, 3, 6, 8])
        w_cur = randn(rng)
        a_cur = rand(rng, ["0", "1"])
        y_cur = 0
        for (idx, v) in enumerate(visits)
            dt = idx == 1 ? 1 : v - visits[idx - 1]
            if idx > 1
                prev_a = rows[end].a == "1" ? 1.0 : 0.0
                prev_w = rows[end].w
                # Hurdle/count-compatible non-negative integer outcome scaling with Δt
                rate = exp(-0.2 + 0.7 * prev_a + 0.6 * arm_num + 0.3 * prev_w + log(dt))
                y_cur = rand(rng) < 0.25 ? 0 : max(1, round(Int, rate * (0.8 + 0.4 * rand(rng))))
                w_cur = 0.4 * prev_w + 0.5 * randn(rng)
                a_cur = rand(rng) < (1 / (1 + exp(-0.4 * w_cur))) ? "1" : "0"
            end
            push!(rows, (
                mouse_id = "M$(m)",
                visit = v,
                arm = arm,
                a = a_cur,
                w = w_cur,
                y = y_cur,
            ))
        end
    end
    # Add a single-visit mouse that contributes 0 transitions
    push!(rows, (mouse_id = "M_single", visit = 1, arm = "R", a = "0", w = 0.1, y = 1))
    df = DataFrame(rows)

    spec = TransitionPanelSpec(
        id_col = :mouse_id,
        time_col = :visit,
        state_cols = [:a, :w, :y],
        static_cols = [:arm],
        min_gap = 1,
        max_gap = 4,
    )
    dag = TemporalDAGSpec(
        nodes = [
            TemporalNodeSpec(:arm; temporal_support = FromOnsetSupport(0)),
            TemporalNodeSpec(:w),
            TemporalNodeSpec(:a),
            TemporalNodeSpec(:y),
        ],
        edges = [
            (:arm, :y, 0),
            (:w, :a, 0),
            (:w, :y, 1),
            (:a, :y, 1),
        ],
    )

    @testset "discrete_lmtp transition plan with Δt and unit clustering" begin
        plan = plan_transition_estimation(
            spec, df;
            dag = dag,
            treatment = :a,
            outcome = :y,
            lag = 1,
            engine = :discrete_lmtp,
        )
        @test plan isa TransitionEstimationPlan
        @test plan.engine === :discrete_lmtp
        @test plan.treatment === :a_prev
        @test plan.outcome === :y
        @test plan.cluster_col === :id
        @test plan.source_id_col === :mouse_id
        @test plan.dt_col === :delta_t
        @test plan.offset_col === nothing
        @test plan.n_units == n_mice
        @test plan.skipped_gaps == 1  # mouse 1 gap 4 -> 10
        @test plan.irregular_gaps
        @test plan.identifiable
        @test :w_prev in plan.adjustment_columns
        @test :delta_t in plan.adjustment_columns
        @test :id in propertynames(plan.data)

        res = run_estimation_plan(
            plan;
            arm_hi = "1",
            arm_ref = "0",
            levels = ["0", "1"],
            folds = 3,
            learners_outcome = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(21),
        )
        @test isfinite(res.estimate)
        @test isfinite(res.se) && res.se > 0
        @test res.covariance_kind === :cluster
        @test res.n_clusters == n_mice
        @test res.n_units == n_mice
        @test res.n_transitions == plan.n_transitions
        @test res.skipped_gaps == 1
        @test res.dt_col === :delta_t
        @test res.cluster_col === :id

        # Log-transformed Δt covariate mode
        plan_log = plan_transition_estimation(
            spec, df;
            dag = dag,
            treatment = :a,
            outcome = :y,
            lag = 1,
            dt_transform = :log,
        )
        @test :log_delta_t in plan_log.adjustment_columns
        @test !(:delta_t in plan_log.adjustment_columns)
        @test plan_log.data.log_delta_t ≈ log.(Float64.(plan_log.data.delta_t))
    end

    @testset "bayesian_cluster_hurdle with log.(Δt) effort offset" begin
        plan_hurdle = plan_transition_estimation(
            spec, df;
            dag = dag,
            treatment = :arm,
            outcome = :y,
            lag = 1,
            skip = [:a],
            baseline = [:w_prev],
            engine = :bayesian_cluster_hurdle,
        )
        @test plan_hurdle.engine === :bayesian_cluster_hurdle
        @test plan_hurdle.treatment === :arm
        @test plan_hurdle.outcome === :y
        @test plan_hurdle.cluster_col === :id
        @test plan_hurdle.offset_col === :log_delta_t
        @test !(:delta_t in plan_hurdle.adjustment_columns)
        @test !(:log_delta_t in plan_hurdle.adjustment_columns)
        @test :w_prev in plan_hurdle.adjustment_columns
        @test plan_hurdle.data.log_delta_t ≈ log.(Float64.(plan_hurdle.data.delta_t))

        p_cov = 2 + length(plan_hurdle.adjustment_columns)  # intercept + treatment + covariates
        prior = ClusterHurdlePrior(;
            presence = ClusterLogisticPrior(;
                mean = zeros(p_cov),
                covariance = 4.0 .* Matrix{Float64}(I, p_cov, p_cov),
                cluster_shape = 2.5,
                cluster_scale = 0.5,
            ),
            intensity = ClusterCountPrior(;
                mean = zeros(p_cov),
                covariance = 4.0 .* Matrix{Float64}(I, p_cov, p_cov),
                cluster_shape = 2.5,
                cluster_scale = 0.5,
                log_dispersion_mean = 0.0,
                log_dispersion_sd = 1.5,
            ),
        )
        fit = run_estimation_plan(plan_hurdle; prior = prior, family = :poisson)
        @test fit isa BayesianClusterHurdleFit
        @test fit.converged
        @test fit.cluster === :id
        @test fit.offset === :log_delta_t
        @test fit.metadata.has_offset
        @test fit.metadata.offset_column === :log_delta_t
    end

    @testset "cluster_permutation_contrast wired by spec.id_col" begin
        plan_perm = plan_transition_estimation(
            spec, df;
            dag = dag,
            treatment = :arm,
            outcome = :y,
            lag = 1,
            skip = [:a],
            engine = :cluster_permutation,
        )
        @test plan_perm.engine === :cluster_permutation
        @test plan_perm.treatment === :arm
        @test plan_perm.cluster_col === :id
        @test :delta_t in plan_perm.adjustment_columns

        perm_res = run_estimation_plan(
            plan_perm;
            arm_hi = "SS",
            arm_ref = "R",
            n_perm = 200,
            rng = StableRNG(31),
        )
        @test perm_res isa ClusterPermutationResult
        @test isfinite(perm_res.estimate)
        @test 0.0 <= perm_res.p_value <= 1.0
        @test isfinite(perm_res.se) && perm_res.se > 0
        @test perm_res.n_clusters_hi + perm_res.n_clusters_ref == n_mice
    end

    @testset "transition validation & identification gates" begin
        # Zero-dt rejected when log(Δt) offset is requested
        df_zero_dt = DataFrame(
            mouse_id = ["A", "A", "B", "B"],
            visit = [1, 1, 1, 2],
            arm = ["R", "R", "SS", "SS"],
            y = [1, 2, 1, 3],
        )
        spec0 = TransitionPanelSpec(
            id_col = :mouse_id, time_col = :visit,
            state_cols = [:y], static_cols = [:arm], min_gap = 0,
        )
        @test_throws ArgumentError plan_transition_estimation(
            spec0, df_zero_dt;
            treatment = :arm, outcome = :y, engine = :bayesian_cluster_hurdle,
        )

        # Empty transitions gated on run_estimation_plan
        spec_empty = TransitionPanelSpec(
            id_col = :mouse_id, time_col = :visit,
            state_cols = [:a, :w, :y], static_cols = [:arm],
            min_gap = 100,
        )
        plan_empty = plan_transition_estimation(
            spec_empty, df; treatment = :a, outcome = :y,
        )
        @test plan_empty.n_transitions == 0
        @test_throws ArgumentError run_estimation_plan(
            plan_empty; arm_hi = "1", arm_ref = "0", levels = ["0", "1"],
        )

        # Unidentified transition plan refused unless declared exploratory
        plan_id = plan_transition_estimation(
            spec, df; dag = dag, treatment = :a, outcome = :y, lag = 1,
        )
        plan_unid = TransitionEstimationPlan(
            plan_id.spec, plan_id.engine, plan_id.treatment, plan_id.outcome,
            plan_id.adjustment_columns, plan_id.cluster_col, plan_id.source_id_col,
            plan_id.dt_col, plan_id.offset_col, plan_id.lag, plan_id.data,
            plan_id.n_units, plan_id.n_transitions, plan_id.skipped_gaps,
            plan_id.irregular_gaps, false, :none,
            plan_id.handle_missing, plan_id.weight_truncation,
            plan_id.selection_certificate, plan_id.runner_kwargs,
        )
        @test !plan_unid.identifiable
        @test_throws ArgumentError run_estimation_plan(
            plan_unid; arm_hi = "1", arm_ref = "0", levels = ["0", "1"],
        )
        exp_res = @test_logs (:warn, r"exploratory") match_mode = :any run_estimation_plan(
            plan_unid;
            arm_hi = "1", arm_ref = "0", levels = ["0", "1"],
            on_unidentified = :exploratory,
            folds = 2, learners_outcome = (:glm, :mean), rng = StableRNG(41),
        )
        @test !exp_res.identifiable
        @test exp_res.identification_status === :not_identified_by_procedure
    end
end
