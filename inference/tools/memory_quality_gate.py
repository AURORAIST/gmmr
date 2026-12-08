"""A successful context-replay control cannot substitute for latent-memory recall."""

import math

ARMS = ("empty", "stored_off", "stored_on", "full_history_control", "reimported_on")


def assess(cases, *, users, minimum_accuracy=1.0):
    if type(users) is not int or users < 1:
        raise ValueError("Expected a positive probe user count")
    if type(minimum_accuracy) not in (float, int) or not math.isfinite(minimum_accuracy) or not 0 < minimum_accuracy <= 1:
        raise ValueError("Expected an explicit finite accuracy threshold in (0, 1]")
    rows = {arm: {} for arm in ARMS}
    for row in cases:
        arm, user = row["arm"], row["user"]
        if arm not in rows or type(user) is not int or not 0 <= user < users or user in rows[arm]:
            raise ValueError("Invalid or duplicate quality arm/user")
        if type(row["correct"]) is not bool or not isinstance(row.get("other_user_codes"), list):
            raise ValueError("Quality evidence requires explicit correctness and other-user findings")
        rows[arm][user] = row
    if any(set(group) != set(range(users)) for group in rows.values()):
        raise ValueError("Incomplete quality controls; missing probes cannot shrink the denominator")
    summaries = {}
    for arm, group in rows.items():
        completed = [row for row in group.values() if row["finish_reason"]["type"] == "stop"]
        correct = sum(row["correct"] for row in completed)
        summaries[arm] = dict(probes=users, completed=len(completed), correct=correct,
            accuracy=correct / users, other_user_findings=sum(bool(r["other_user_codes"]) for r in group.values()))
    latent = all(summaries[a]["accuracy"] >= minimum_accuracy and summaries[a]["other_user_findings"] == 0
                 for a in ("stored_on", "reimported_on"))
    context = summaries["full_history_control"]["accuracy"] >= minimum_accuracy
    return dict(minimum_accuracy=minimum_accuracy, quality=summaries, latent_recall_passed=latent,
        context_control_passed=context, memory_quality_passed=latent and context,
        scope="Fixed personal-code probe only; context replay is an explicit control, not a memory replacement")
