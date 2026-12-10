"""原方法搜索机制的动态适配：共享变化触发、连续负载，非ADMTune消融替身。"""
from .baseline_strategies import AgenticDBStrategy, AgentTuneStrategy, StrategyStopped, context_record
from .budget import BudgetExhausted
from .controller import Controller, Policy
from .formal_baselines import BaselineLLM
from .security import redact

GOAL = ("minimize measured end-to-end P95 latency in milliseconds under a fixed offered request stream. "
        "Internal objective_value / score = 1 / P95(ms), higher is better; it is NOT TPS or TPS/P95.")


def native_record(trial):
    r = trial.to_dict()
    r["value"] = 1/trial.value if trial.trainable and trial.constraints_ok else None
    r["metadata"] = {**r["metadata"], "p95_latency_ms": trial.value, "raw_tps": None,
                     "internal_score_metric": "inverse_p95"}
    return r


class PhaseBudgetLLM(BaselineLLM):
    def __init__(self, *args, available, **kwargs):
        super().__init__(*args, **kwargs)
        self.available = available

    def complete(self, *args, **kwargs):
        seconds = self.available()
        # Do not send a request with a single-digit read timeout: it creates
        # an avoidable provider failure and consumes a real tuning slot.
        if seconds < 30:
            raise BudgetExhausted("Not enough phase time for a bounded LLM request")
        original = self.client.timeout_s
        self.client.timeout_s = max(30, min(original, int(seconds)))
        try:
            return super().complete(*args, **kwargs)
        finally:
            self.client.timeout_s = original


class NativeDynamicController(Controller):
    def __init__(self, *, method, llm, workload, **kwargs):
        kwargs["policy"] = Policy(surrogate_gate=False, min_gain=0 if method == "AgentTune" else .01,
                                  final_repeats=1)
        super().__init__(**kwargs)
        self.method, self.native_llm, self.workload = method, llm, workload
        self.strategy = None
        self.phase_cache = []
        self.phase_context = None

    def begin_phase(self, phase_id, context):
        is_dynamic = self.method in {"Dynamic-AgenticDB", "ADMTune-DynamicCache"}
        is_agenticdb = self.method in {"AgenticDB", "Dynamic-AgenticDB", "ADMTune-DynamicCache"}
        if is_dynamic and self.strategy is not None and self.phase_context is not None:
            record = getattr(self.strategy, "best_record", None)
            if record and record.get("config"):
                self.phase_cache.append({
                    "context": list(self.phase_context), "config": dict(record["config"]),
                    "value": record.get("value"), "phase_id": self.phase_id,
                })
        prior_rounds = list(self.strategy.rounds) if is_agenticdb and self.strategy else []
        self.phase_id, self.last_context, self.active = phase_id, list(context), False
        self.phase_context = list(context)
        self.baseline = self.best_value = None
        start_config = dict(self.current)
        if is_dynamic and self.phase_cache:
            def distance(item):
                return sum((float(a) - float(b)) ** 2
                           for a, b in zip(item["context"], context)) ** .5
            nearest = min(self.phase_cache, key=distance)
            if distance(nearest) <= 0.25:
                start_config = dict(nearest["config"])
                self.store.event("phase_cache_hit", {
                    "phase_id": phase_id, "source_phase": nearest["phase_id"],
                    "distance": distance(nearest), "configuration": start_config,
                })
            else:
                self.store.event("phase_cache_miss", {
                    "phase_id": phase_id, "nearest_distance": distance(nearest),
                })
        self.current = dict(start_config)
        self.best_config = dict(start_config)
        r = self.trial(self.current, context, kind="baseline")
        if not (r.trainable and r.constraints_ok):
            self.store.event("stage_stopped", {"reason": "Invalid native baseline", "phase_id": phase_id})
            return
        self.baseline = self.best_value = r.value
        # 输入仅取当前观察到的SQL特征和已执行记录，不提供未来A/B标签。
        workload = {**self.workload, "observed": self.diagnostics(), "objective": GOAL}
        cls = AgenticDBStrategy if is_agenticdb else AgentTuneStrategy
        self.strategy = cls(self.space, self.native_llm, workload, self.store.event, objective_text=GOAL)
        transformed = native_record(r)
        if is_agenticdb:
            self.strategy.rounds = prior_rounds
            self.strategy.current_workload_phase = phase_id
            self.strategy.physical_execution = ("Continuous external stream; last accepted config remains active "
                "between trials. Rejected trials restore the incumbent, not the original startup config.")
            self.strategy.best_record = transformed
            self.strategy.earlier_phase_measurements = [
                context_record(native_record(t)) for t in self.store.trials()
                if t.phase_id != phase_id and t.trainable and t.constraints_ok][-5:]
        else:
            self.strategy.initial_record = transformed
        self.active = True
        self.store.event("native_phase_restart", {"method": self.method, "phase_id": phase_id,
            "search_state_reinitialized": True, "measured_history_retained": True,
            "shared_change_trigger": True, "gp_used": False, "reflexion_used": False})

    def fit(self, context):
        self.gp.fitted = False

    def reflect(self, events, *, force=False):
        if force:
            self.store.event("native_no_added_reflexion", {"phase_id": self.phase_id, "method": self.method})

    def step(self):
        if not self.active or self.detector.state != "stable" or self.detector.changed_count:
            return None
        try:
            self.ledger.ensure_time(self.executor.estimated_trial_seconds)
            records = [native_record(t) for t in self.store.trials()]
            config, kind, decision = self.strategy.propose(records, self.current)
        except (BudgetExhausted, StrategyStopped) as exc:
            self.active = False
            self.store.event("native_search_stopped", {"phase_id": self.phase_id, "reason": str(exc)})
            return None
        except (ValueError, KeyError, TypeError) as exc:
            self.active = False
            self.store.event("native_proposal_invalid", {"phase_id": self.phase_id, "reason": redact(str(exc))})
            return None
        self.store.event("native_selection", {"phase_id": self.phase_id, "method": self.method,
                                             "decision": decision, "config": config})
        r = self.trial(config, self.last_context, kind=kind)
        if r.metadata.get("accepted"):
            self.best_value, self.best_config = r.value, dict(r.config)
        self.strategy.observe(native_record(r))
        if not (r.trainable and r.constraints_ok):
            self.active = False
        return r
