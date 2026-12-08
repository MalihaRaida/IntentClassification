"""Intent taxonomy text for LLM prompts, condensed from AnnotationScheme.pdf."""

DEFINITIONS = {
    "RC": ("Request a Change",
           "Directs the recipient to modify code, docs, tests or config; action is expected. "
           "Markers: imperatives (rename, remove, add, fix), should/must/needs to. "
           "Rhetorical directive questions (\"Shouldn't this be snake_case?\") are RC."),
    "SP": ("Suggest / Propose",
           "Offers an alternative as an option, not a requirement. "
           "Markers: you could, consider, might want to, alternatively, what about, up to you, not a blocker."),
    "RQ": ("Request Clarification",
           "Seeks information, rationale or understanding; expects an answer, not a code change. "
           "Markers: Why did you...? What does this...? Can you explain...?"),
    "CN": ("Raise a Concern / Uncertainty",
           "Flags a potential problem or risk without prescribing a fix. "
           "Markers: this might, I'm not sure this handles, I'm concerned that, this could."),
    "EX": ("Provide an Explanation",
           "Supplies rationale, context or a direct answer to a question. "
           "Markers: because, the reason is, for context, note that, yes that's intentional."),
    "AK": ("Acknowledge",
           "Expresses a stance (approval, disagreement, appreciation, acceptance) without new information. "
           "Markers: LGTM, Good catch!, Makes sense, I disagree, Thanks."),
    "CR": ("Coordinate the Review",
           "Manages review logistics: assignment, timing, blocking status, follow-ups, pinging people. "
           "Markers: cc @..., could you review, let's wait until, I'll do it in a follow-up PR."),
    "VF": ("Request Validation",
           "Asks the recipient to empirically verify behaviour: run tests, add a test, reproduce a bug, "
           "check a platform. Markers: Can you verify..., Does this work on..., Can you add a test for..."),
    "OB": ("Report an Observation",
           "States a neutral factual finding about existing code without directing action or calling it a problem. "
           "Markers: The existing implementation already..., I noticed that..., This was already present."),
    "AT": ("Action Taken",
           "Reports that a change, fix or investigation has already been completed. "
           "Markers: I've updated..., Fixed in commit..., Done, I have removed this."),
}

PRIORITY = ["RC", "VF", "SP", "CN", "RQ", "EX", "OB", "AK", "AT", "CR"]


CONTEXT_NOTES = {
    "C1": "the code under review (the diff hunk the comment is attached to)",
    "C2": "the preceding comment in the same review thread",
    "C3": "the pull request title and description",
    "C4": ("the pull request title and description, the code under review (the diff hunk the comment "
           "is attached to) and the preceding comment in the same review thread"),
}


def system_prompt(context: str = "C0") -> str:
    lines = [
        "You are an expert annotator of code review comments on GitHub pull requests.",
        "Classify the communicative intent of a single review comment into exactly one of these categories:",
        "",
    ]
    for code, (name, desc) in DEFINITIONS.items():
        lines.append(f"{code} - {name}: {desc}")
    lines += [
        "",
        "Rules:",
        "- Label what the comment does, not what it looks like (a question that functions as a directive is RC).",
        "- Assign exactly one label. If two labels are equally plausible, pick the one that comes first in "
        "this priority order: " + " > ".join(PRIORITY) + ".",
        "- Answer with only the two-letter code (e.g. RC) and nothing else.",
    ]
    if context in CONTEXT_NOTES:
        lines.insert(-1, f"- You are also given {CONTEXT_NOTES[context]} as background. Use it only to "
                         "interpret the review comment; label the review comment itself, not the context.")
    return "\n".join(lines)


def user_prompt(comment: str, max_chars: int = 2000, context: str = "", heading: str = "Context") -> str:
    """Comment first, then (for C1-C3) a labelled context block, then the answer cue."""
    comment = comment if len(comment) <= max_chars else comment[:max_chars] + " [...]"
    text = f"Review comment:\n\"\"\"\n{comment}\n\"\"\"\n\n"
    if not context:
        return text + "Intent label:"
    return text + f"{heading}:\n\"\"\"\n{context}\n\"\"\"\n\nIntent label of the review comment:"
