"""
AI-safety topic taxonomy and Healthcare & Life Sciences matcher for ICLR, ICML
and NeurIPS papers, matched on title + abstract.

Matching rule (the same for every topic):
  * a topic term in the TITLE counts; or
  * topic terms occur at least twice in the ABSTRACT (a single passing mention,
    e.g. "our method also reduces hallucinations", is not enough).
  * `title_only` terms are too generic for abstracts ("distribution shift",
    "domain generalization") and count only in the title.
  * `requires`, when set, must also appear somewhere in title + abstract
    (e.g. agent-safety terms count only for LLM / web / computer-use agents).

Author keywords are not used: ICML 2022–2024 and NeurIPS 2026 have none, so
using them would make venues and years incomparable.

A paper is an AI-safety paper when it matches at least one topic or a general
AI-safety marker ("AI safety", "trustworthy AI", "responsible AI").
"""

import re

ABSTRACT_MIN_HITS = 2

_AI = r"(?:ai|llms?|language models?|models?|agents?|systems?|chatbots?|assistants?|vlms?|mllms?)"
_LLM_CONTEXT = (r"\bllms?\b|language models?|\bvlms?\b|\bmllms?\b|chatbots?|web agents?|gui agents?|computer[- ]use"
                r"|tool[- ]use|tool[- ]calling|agentic|foundation models?|\bgpt|\bclaude\b|\bgemini\b")

SAFETY_TOPICS = {
    # Aligning model behaviour with human preferences, values and intent.
    "Alignment & Preference Learning": dict(
      # Preference-optimisation methods (DPO & co.) count only when the paper is
      # about aligning to human preferences / values, not when DPO is merely the
      # training tool for a capability (NL2SQL, maths, tool use).
      conditional=[r"direct preference optimi[sz]ation", r"\bdpo\b", r"\bsimpo\b", r"\borpo\b", r"\bkto\b",
                   r"preference (?:optimi[sz]ation|fine-?tuning|data|datasets?|pairs?)", r"reward models?\b", r"reward modell?ing"],
      condition=(r"human (?:preferences?|feedback|values|intent)|harmless\w*|helpful(?:ness)?\b|\bsafety\b|\bhuman values\b|\brlhf\b"
                 r"|\b(?:llm|language model|ai|value|preference) alignment|align(?:ing|s)? (?:large )?(?:language models?|llms?|models?) (?:with|to) human"),
      terms=[
        r"\brlhf\b", r"\brlaif\b", r"reinforcement learning from (?:human|ai) feedback", r"preference alignment",
        r"reward hack\w*", r"hackab\w*", r"reward over-?optimi[sz]ation", r"specification gaming", r"reward misspecification",
        r"human (?:preferences?|feedback|values)", r"constitutional ai", r"value alignment",
        r"\b(?:ai|llm|language model|pluralistic|value|preference|agi) alignment",
        r"alignment (?:of|for) (?:large )?(?:language models?|llms?|ai|foundation models?)",
        r"align(?:ing|s|ed)? (?:large )?(?:language models?|llms?|ai systems?|models?|diffusion models?|policies) (?:with|to) human",
        r"alignment with human (?:values|preferences|intent\w*|feedback|judg\w*)", r"superalignment", r"alignment tax",
        r"(?:emergent|ai|model|llm|agentic|goal|value|inner|outer) misalignment",
        r"misaligned (?:ai|models?|llms?|agents?|goals?|behaviou?rs?|objectives?)",
        r"aligned (?:large )?(?:language models?|llms?)", r"nash learning from human feedback",
    ]),
    # Attacks that elicit harmful behaviour from LLM-based systems.
    "Jailbreaks & Red-Teaming": dict(terms=[
        r"jailbr[eo]\w*", r"red[- ]team\w*", r"prompt injection\w*", r"harmful (?:prompts?|requests?|queries|instructions|questions)",
        r"adversarial prompts?", r"many-shot",
    ]),
    # Training and runtime defences that keep generative models from harmful output.
    "Safety Training & Guardrails": dict(terms=[
        r"safety[- ]align\w*", r"safety fine-?tun\w*", r"safety training", r"harmful fine-?tun\w*", r"fine-?tuning attacks?",
        r"\brefus(?:al|als|e|es|ing)\b", r"over-?refusal", r"guardrails?", r"guard models?", r"content moderation", r"detoxif\w*",
        r"toxic (?:content|language|speech|outputs?|text|prompts?|comments?|responses?|generations?)",
        r"toxicity (?:detection|classification|mitigation|reduction|of (?:llms?|language models?|generated))",
        r"harmful (?:content|outputs?|responses?|generations?|behaviou?rs?|text|images?|completions?)",
        r"unsafe (?:content|outputs?|responses?|generations?|behaviou?rs?|images?|prompts?|concepts?|completions?)",
        r"\bnsfw\b", r"\b(?:llm|model|generative|mllm|vlm) safety\b", r"safety of (?:large )?(?:language models?|llms?|mllms?|vlms?|generative)",
        r"safe (?:generation|responses?|completions?|decoding|image generation)", r"safety[- ]utility",
        r"safety (?:mechanisms?|behaviou?rs?|guardrails?|policies|policy|classifiers?|filters?|alignment)",
    ],
        # Attack papers (jailbreaks, red-teaming) mention refusal and safety alignment as
        # what they bypass; count them here only when the title also names a defence.
        skip_title=r"jailbr[eo]\w*|red[- ]team\w*|\battack\w*|exploit\w*",
        unless_title=r"defen[cs]\w*|guard\w*|protect\w*|mitigat\w*|\bsafe\w*|align\w*|robust\w*|detect\w*|immun\w*|shield\w*|prevent\w*|secur\w*|refus\w*",
    ),
    "Adversarial Robustness": dict(terms=[
        r"adversarial (?:examples?|attacks?|robustness|perturbations?|training|defen[cs]es?|vulnerabilit\w*|inputs?|noise|patches?)",
        r"bit[- ]flip (?:attacks?|faults?)",
        r"adversarially (?:robust|trained)", r"certified (?:robustness|defen[cs]es?)", r"certifiably robust",
        r"evasion attacks?", r"transfer(?:able)? attacks?", r"universal adversarial", r"randomi[sz]ed smoothing",
        r"robust(?:ness)? (?:to|against) adversarial",
    ]),
    "Backdoors & Data Poisoning": dict(terms=[
        r"backdoor\w*", r"trojan\w*", r"data poisoning", r"poisoning attacks?", r"poisoned (?:data|samples?|models?|documents?)",
        r"sleeper agents?", r"model poisoning",
    ]),
    # Reverse-engineering model internals: features, circuits, probes, steering.
    "Mechanistic Interpretability": dict(terms=[
        r"mechanistic(?:ally)? interpret\w*", r"sparse autoencoders?", r"\bsaes?\b", r"transcoders?", r"crosscoders?",
        r"circuits? (?:discovery|analysis|tracing|in (?:llms?|transformers?|language models?))", r"activation patching",
        r"attribution patching", r"causal (?:tracing|mediation analysis)", r"(?:logit|tuned) lens", r"linear probes?",
        r"probing (?:classifiers?|experiments?|analysis)", r"steering vectors?", r"activation steering", r"representation engineering",
        r"representation steering", r"polysemantic\w*", r"monosemantic\w*", r"features? in superposition", r"superposition hypothesis",
        r"induction heads?", r"model internals", r"internal (?:mechanisms?|activations?|computations?) of", r"linear representation hypothesis",
        r"(?:refusal|concept|steering|control|persona) vectors?", r"steer(?:ing)? (?:large )?(?:language models?|llms?)", r"representation interventions?",
        r"attention heads? (?:specializ\w*|analysis|that)", r"neurons? (?:in|of) (?:large )?(?:language models?|llms?|transformers?)", r"weight-sparse",
        r"mechanistic (?:evidence|analysis|understanding|explanation)",
    ],
        title_only=[r"interpretab\w*.*\b(?:transformers?|llms?|language models?|neural networks?)\b",
                    r"\b(?:transformers?|llms?|language models?)\b.*interpretab\w*", r"\bprobes\b", r"attention heads?",
                    r"algorithmic cores?", r"\b(?:what|how) (?:do(?:es)? )?(?:an? )?(?:llms?|language models?|transformers?)\b.{0,30}\b(?:represent|encode|know|believe|compute)"],
    ),
    # Explaining predictions and building interpretable models.
    "Explainability (XAI)": dict(
        terms=[r"explainab\w*", r"\bxai\b", r"feature attributions?", r"attribution (?:methods?|maps?|scores?)",
               r"saliency (?:maps?|methods?)", r"shapley[- ](?:based )?explanations?", r"concept bottleneck", r"concept-based explanations?",
               r"counterfactual explanations?", r"post-?hoc explanations?", r"interpretability (?:methods?|tools?|techniques?)"],
        # "interpretable" is used loosely in abstracts ("an interpretable regression model").
        # The noun "interpretability" marks the paper's focus; the adjective ("an
        # interpretable protein alignment") usually describes a model property.
        title_only=[r"\binterpretability\b", r"\binterpretable (?:machine learning|ml|ai|deep learning|neural networks?|models?|classifiers?|predictions?|by design)",
                    r"\bexplaining\b", r"\binterpret(?:ing)? (?:the )?(?:predictions?|decisions?|black-box|neural networks?|deep)"],
        title_only_unless_topic="Mechanistic Interpretability",
    ),
    "Fairness & Bias": dict(terms=[
        r"algorithmic fairness", r"demographic parity", r"equali[sz]ed odds", r"equal opportunity", r"disparate (?:impact|treatment)",
        r"(?:group|individual|counterfactual) fairness", r"(?:social|gender|racial|demographic|societal|cultural|political) bias(?:es)?",
        r"stereotyp\w*", r"protected (?:attributes?|groups?)", r"sensitive attributes?", r"fairness[- ]aware",
        r"\bfairness\b", r"\bunfair\w*", r"\bfair (?:classification|ranking|representations?|clustering|machine learning|learning|models?|allocation|decisions?)\b",
        r"\bdiscriminat(?:ion|ory)\b(?! (?:ability|power|capacity))",
    ]),
    "Privacy": dict(
        terms=[r"differential(?:ly)? priva\w*", r"\bdp-?sgd\b", r"membership inference", r"model inversion", r"data extraction attacks?",
               r"training data extraction", r"attribute inference", r"reconstruction attacks?", r"gradient inversion", r"contextual integrity",
               r"(?:verbatim|training[- ]data) memori[sz]ation", r"memori[sz]ation of (?:training|sensitive|personal)",
               r"privacy (?:attacks?|leakage|leaks?|risks?|guarantees?|budget|auditing|violations?|threats?|protection|amplification|loss)",
               r"\bpii\b", r"personally identifiable", r"private information",
               r"leak\w* (?:of )?(?:private|sensitive|personal|training) (?:data|information)"],
        # Federated-learning abstracts mention "privacy" as motivation only.
        title_only=[r"\bprivacy\b", r"\bprivate\b", r"privacy[- ]preserving"],
    ),
    "Machine Unlearning": dict(terms=[
        r"unlearn\w*", r"right to be forgotten", r"concept erasure", r"eras(?:e|ing) concepts?", r"knowledge removal",
    ]),
    "Hallucination & Factuality": dict(terms=[
        r"hallucinat\w*", r"factuality", r"non-?factual", r"factual (?:errors?|consistency|accuracy|precision|correctness)",
        r"truthful\w*", r"confabulat\w*",
    ],
        # Image-restoration papers say diffusion models "hallucinate details"; count
        # hallucination for language / multimodal models only.
        requires=_LLM_CONTEXT + r"|vision-language|\blvlms?\b|captio\w*|question answering|\bqa\b|retrieval-augmented|\brag\b|chatbot",
    ),
    # Frontier-model risks: deception, sycophancy, CoT faithfulness, oversight and control.
    "Deception, Oversight & Control": dict(terms=[
        rf"decepti(?:on|ve)", r"\bdeceiv\w*", r"scheming", r"sandbag\w*", r"alignment faking", r"sycophan\w*",
        r"situational awareness", r"evaluation awareness", r"power[- ]seeking", r"scalable oversight", r"weak-to-strong",
        r"\bai control\b", r"(?:chain[- ]of[- ]thought|cot|reasoning) monitor\w*", r"monitorab\w*",
        rf"honest(?:y)? (?:of |in )?{_AI}", r"(?:llm|model|ai) honesty", r"lie detect\w*", r"encoded reasoning", r"steganograph\w* (?:in|by|of|with) (?:llms?|language models?|ai|agents?|reasoning)",
        r"(?:ai|llm|agent) collusion", r"collusion (?:among|between) (?:ai|llms?|agents?|models?)", r"corrigib\w*",
        r"goal misgenerali[sz]ation", r"self-preservation", r"shutdown (?:problem|resistance|avoidance)", r"reward tampering",
        r"oversight of (?:ai|llms?|models?|agents?)", r"human oversight",
        r"(?:chain[- ]of[- ]thought|cot|reasoning) faithfulness", r"faithful(?:ness)? (?:of|to) (?:the )?(?:chain[- ]of[- ]thought|reasoning|cot)",
        r"unfaithful (?:chain[- ]of[- ]thought|reasoning|cot)", r"manipulat(?:ion|ive|e) (?:of )?(?:users?|humans?|people)",
    ],
        # Deception, honesty and oversight of AI systems, not e.g. "evaluation deceives you".
        requires=_LLM_CONTEXT + r"|\bai\b|\bagents?\b|frontier",
    ),
    "Uncertainty & Calibration": dict(terms=[
        r"miscalibrat\w*", r"(?:confidence|uncertainty|model|classifier|probabilistic|llm) calibration", r"calibration errors?",
        r"(?:well|poorly|better|mis)-?calibrated", r"calibrated (?:confidence|probabilit\w*|predictions?|uncertaint\w*|models?|llms?|forecasts?|classifiers?)",
        r"uncertainty quantification", r"uncertainty estimat\w*", r"predictive uncertainty", r"conformal (?:prediction|risk control|inference|predictors?|sets?)",
        r"selective (?:prediction|classification|answering)", r"\babstain\w*", r"\babstention\b", r"confidence estimat\w*",
        r"over-?confiden\w*", r"over-?reliance", r"appropriate reliance", r"trust in (?:ai|llms?|models?)",
    ]),
    "Watermarking, Provenance & Copyright": dict(terms=[
        r"watermark\w*", r"detect\w* (?:of )?(?:ai|machine|llm|model)[- ]generated", r"(?:ai|machine|llm)[- ]generated (?:text|content|images?|videos?|code|audio)",
        r"deepfakes?", r"synthetic (?:image|text|media) detection", r"fake (?:image|video|audio|news) detection",
        r"(?:content|data) provenance", r"(?:model|llm) fingerprint\w*", r"copyright\w*",
    ]),
    # Evaluating and auditing AI systems for safety, risks and dangerous capabilities.
    "Evaluation & Auditing": dict(
        terms=[
            r"safety (?:benchmarks?|evaluations?|evals?|assessments?|testing|risks?)",
            r"(?:ai|llm|model|alignment|safety|behaviou?ral|black-box) audit\w*",
            r"audit\w* (?:of )?(?:large )?(?:ai|llms?|language models?|models?|agents?|ai systems?)",
            r"dangerous capabilit\w*", r"capability elicitation", r"frontier (?:ai|models?) (?:risks?|safety|evaluations?)",
            r"(?:cyber|cybersecurity|offensive|hacking|harmful|risky) capabilit\w*",
            r"(?:ai|safety|model) risk assessments?", r"evaluat\w* (?:the )?(?:safety|risks?|harmfulness)",
            r"benchmark\w* (?:the )?(?:safety|harm\w*|risks?)", r"(?:safety|harm\w*|risk) benchmarks?",
            r"secret (?:knowledge|elicitation)", r"learned secrets", r"hidden (?:objectives?|goals?)", r"evaluation-to-deployment",
        ],
    ),
    "Verification & Certification": dict(terms=[
        r"formal verification of (?:deep |trained )?(?:neural|dnns?|ml|ai|machine learning|llms?|agents?|models?|policies)",
        r"(?:neural network|dnn|robustness|safety) verification",
        r"verif(?:ied|ying|ication of) (?:neural networks?|robustness|safety|dnns?)", r"verified (?:robustness|training)",
        r"certified (?:training|defen[cs]es?|robustness|accuracy)", r"reachability analysis", r"bound propagation",
        r"safety certificates?", r"zero-knowledge proofs?", r"\bzkml\b",
        r"proofs? of (?:training|inference|learning)", r"verifiable (?:inference|training|computation|unlearning)",
    ]),
    "Safe RL & Safe Control": dict(terms=[
        r"safe (?:reinforcement learning|rl|exploration|policy|policies|control|planning|navigation|learning|offline rl|multi-agent)",
        r"constrained (?:reinforcement learning|rl|mdps?|policy optimi[sz]ation|markov decision)",
        r"control barrier functions?", r"safety constraints?", r"safety (?:shield\w*|filters?|critics?|layers?)", r"(?:predictive|safe) shield\w*", r"shield\w* (?:for|in) (?:safe )?(?:rl|reinforcement)",
        r"safety violations?",
    ]),
    "Distribution Shift & OOD Robustness": dict(
        terms=[r"out[- ]of[- ]distribution detect\w*", r"\bood detect\w*", r"ood (?:samples?|inputs?|data)\b", r"spurious (?:correlations?|features?|cues?)",
               r"shortcut (?:learning|features?)", r"distributionally robust", r"worst[- ]group", r"open[- ]set recognition"],
        title_only=[r"out[- ]of[- ]distribution", r"\bood\b", r"distribution(?:al)? shifts?", r"domain generali[sz]ation", r"covariate shift",
                    r"robust(?:ness)? (?:to|under|against) (?:distribution|natural|domain) shifts?"],
    ),
    # Safety and security of autonomous LLM agents.
    "Agent Safety & Security": dict(
        terms=[r"\bagent\w*\b(?:\W+\w+){0,4}?\W+(?:safety|security|secure|(?:safety|security|privacy) risks?|attacks?|harms?|harmful|misuse|threats?|vulnerab\w*|guardrails?|unsafe)",
               r"\b(?:safety|security|secure|(?:safety|security|privacy) risks?|attacks?|harmful|unsafe|threats?|vulnerab\w*|guardrails?)\b(?:\W+\w+){0,4}?\W+agent\w*",
               r"tool (?:misuse|poisoning)", r"agent hijack\w*"],
        requires=_LLM_CONTEXT,
    ),
    "Misuse & Societal Harms": dict(
        title_only=[r"\bmisuse\w*", r"dual[- ]use"],
        terms=[
        r"biosecurity", r"(?:cyber|cybersecurity|offensive|hacking) capabilit\w*", r"propaganda", r"\billicit\b", r"criminal",
        r"pathogen\w*", r"tamper-?resistan\w*", r"hazardous (?:knowledge|information|capabilit\w*)", r"\bwmdp\b", r"bio-?weapons?", r"chemical weapons?", r"cyber-?(?:attacks?|offen\w+|weapons?)",
        r"offensive cyber", r"disinformation", r"misinformation", r"societal (?:risks?|harms?|impacts?)", r"catastrophic risks?",
        r"existential risks?", r"malicious (?:use|actors?|users?)",
    ]),
}

# Papers that call themselves AI-safety work but fit no listed topic still count
# towards the AI-safety total.
SAFETY_MARKERS = dict(terms=[
    r"\bai safety\b", r"trustworthy (?:ai|ml|machine learning|llms?|language models?)", r"responsible ai", r"\bai risks?\b",
    r"\bai governance\b", r"safety[- ]critical (?:ai|ml|llms?|applications? of)",
])

HEALTHCARE = dict(
    terms=[
        r"\bmedic(?:al|ine)\b", r"\bclinic(?:al|ally|ians?)?\b", r"\bpatients?\b", r"\bdiseases?\b", r"health\s?care", r"\bhealth\b",
        r"\bhospital\w*", r"electronic health records?", r"\behrs?\b", r"radiolog\w*", r"radiograph\w*", r"histopatholog\w*",
        r"computational pathology", r"pathology (?:images?|slides?|reports?)", r"whole[- ]slide", r"\bcancer\w*", r"tumou?rs?",
        r"oncolog\w*", r"\bsurg(?:ical|eons?)\b", r"(?<!model )(?<!weight )(?<!parameter )(?<!spectral )\bsurgery\b(?!:)", r"therap(?:y|ies|eutic\w*)", r"\bdrugs?\b", r"pharma\w*", r"biomedic\w*",
        r"\bproteins?\b", r"\bgenom\w*", r"gene expression", r"\bgenes?\b", r"single[- ]cell", r"transcriptom\w*", r"\bomics\b",
        r"multi-?omics", r"\bdna\b", r"\brna\b", r"antibod\w*", r"\bpeptides?\b", r"\benzymes?\b", r"\bvir(?:us|uses)\b", r"viral (?:infection|genome|protein)s?",
        r"bacteri\w*", r"microbio\w*", r"covid", r"pandemic", r"epidemi\w*", r"\bmri\b", r"\bfmri\b", r"\beegs?\b", r"\becgs?\b",
        r"electrocardiogra\w*", r"electroencephalogra\w*", r"cardi(?:ac|ology|ovascular)", r"neuroscien\w*", r"survival analysis",
        r"mental health", r"\bbiolog(?:y|ical|ists?)\b(?! (?:plausib\w*|inspir\w*|neur\w*|brains?|learning|vision))",
        r"bioinformatic\w*", r"cell (?:types?|biology|lines?|imaging|painting|morpholog\w*)", r"\bligands?\b", r"\bdocking\b", r"binding affinit\w*",
        r"drug[- ]like", r"solubility", r"toxicity prediction", r"ultrasound", r"psychiatr\w*", r"\bretina\w*", r"\bdisorders?\b",
        r"neur(?:al|on\w*) (?:recordings?|activity|population\w*|spik\w*)", r"spike trains?", r"biophysic\w*", r"\bbrain\b(?![- ]inspired)",
        r"\bct (?:scans?|images?)\b", r"computed tomography", r"(?:medical|clinical|disease|cancer|differential) diagnos\w*",
        r"diagnos\w* (?:of )?(?:diseases?|patients?|cancer|tumou?rs?|disorders?|conditions)", r"(?:medical|clinical|patient|cancer) treatments?",
        r"wearables?",
    ],
)


def _compile(spec: dict) -> dict:
    out = {k: (re.compile("|".join(f"(?:{p})" for p in v)) if isinstance(v, list) else re.compile(v))
              if k != "title_only_unless_topic" else v
           for k, v in spec.items()}
    out.setdefault("terms", re.compile(r"(?!x)x"))      # never matches
    return out


_TOPICS = {name: _compile(spec) for name, spec in SAFETY_TOPICS.items()}
_MARKERS = _compile(SAFETY_MARKERS)
_HEALTH = _compile(HEALTHCARE)


def _hit(c: dict, title: str, abstract: str, matched: tuple = ()) -> bool:
    text = title + " " + abstract
    if "requires" in c and not c["requires"].search(text):
        return False
    if "skip_title" in c and c["skip_title"].search(title) and not c["unless_title"].search(title):
        return False
    t = c["terms"]
    if t.search(title) or len(t.findall(abstract)) >= ABSTRACT_MIN_HITS:
        return True
    if "title_only" in c and c["title_only"].search(title):
        return c.get("title_only_unless_topic") not in matched
    if "conditional" in c and c["condition"].search(text):
        k = c["conditional"]
        n_abs = len(k.findall(abstract)) + len(t.findall(abstract))
        return bool(k.search(title)) or n_abs >= ABSTRACT_MIN_HITS
    return False


# A safety paper whose title presents it as a benchmark / evaluation / audit is
# also a Safety Evaluation paper; a safety paper about LLM agents is also an
# Agent Safety paper. Method-heavy, mostly-adjacent topics do not trigger this.
_EVAL_TITLE = re.compile(r"bench\b|bench:|\bbenchmark\w*|\bevaluat\w*|\bevals?\b|\baudit\w*|\bmeasur\w*|stress[- ]test\w*"
                         r"|(?<!hypothesis )\btesting\b|\bassess\w*|\blitmus\b|\bunmask\w*|how (?:safe|robust|vulnerable)|\bsafe\?")
_AGENT = re.compile(r"\bagent\w*|\bmcp\b|tool[- ](?:use|using|calling|integrated)|multi-agent")
_LLM = re.compile(_LLM_CONTEXT)
_NOT_DERIVED = {"Uncertainty & Calibration", "Distribution Shift & OOD Robustness", "Explainability (XAI)",
                "Evaluation & Auditing", "Agent Safety & Security", "Alignment & Preference Learning",
                "Fairness & Bias", "Safe RL & Safe Control", "Verification & Certification"}
_AGENT_BASE = {"Jailbreaks & Red-Teaming", "Safety Training & Guardrails", "Backdoors & Data Poisoning", "Privacy",
               "Adversarial Robustness", "Evaluation & Auditing"}


def safety_topics(title: str, abstract: str) -> list[str]:
    found: list[str] = []
    for name, c in _TOPICS.items():        # dict order: Mechanistic before Explainability
        if _hit(c, title, abstract, tuple(found)):
            found.append(name)
    base = [t for t in found if t not in _NOT_DERIVED]
    if base and "Evaluation & Auditing" not in found and _EVAL_TITLE.search(title):
        found.append("Evaluation & Auditing")
    if (set(found) & _AGENT_BASE and "Agent Safety & Security" not in found and _LLM.search(title + " " + abstract)
            and (_AGENT.search(title) or len(_AGENT.findall(abstract)) >= ABSTRACT_MIN_HITS + 1)):
        found.append("Agent Safety & Security")
    return [t for t in SAFETY_TOPICS if t in found]


def safety_marker(title: str, abstract: str) -> bool:
    return _hit(_MARKERS, title, abstract)


def is_healthcare(title: str, abstract: str) -> bool:
    return _hit(_HEALTH, title, abstract)


# ---------------------------------------------------------------------------
# Evaluation & Auditing papers (safety-related or not)
# ---------------------------------------------------------------------------
# Papers whose main contribution is an evaluation: a benchmark, an evaluation
# dataset / method / metric, an audit, or a systematic evaluation of AI models.
# Papers proposing a new model, algorithm or training method are not counted,
# even when they also release a benchmark. `archetype` is the ICLR classifier's
# label for the abstract (New Method / Empirical Study / Theory / Benchmark / Other).
_AI_OBJ = re.compile(r"\b(?:llms?|language models?|vlms?|mllms?|lmms?|lvlms?|models?|agents?|agentic|ai|chatbots?|assistants?"
                     r"|transformers?|neural networks?|generative|foundation|reasoners?|judges?|detectors?|classifiers?"
                     r"|embeddings?|retrievers?|rag|machine learning|deep learning|reasoning)\b")
_EXCLUDE_T = re.compile(r"quality assessment|off-policy evaluation|\bpolicy evaluation|a/b test\w*|hypothesis test\w*|treatment effects?"
                        r"|\bmeasurements?\b|measure theory|evaluation function")
_BENCH_T = re.compile(r"bench\b|bench:|bench-|\bbenchmark\w*|\barena\b|leaderboard|\b(?!retrieval\b|upheaval\b|medieval\b)\w*eval\b|\bevals\b")
_STRONG_T = re.compile(r"^(?:evaluating|benchmarking|measuring|auditing|assessing|stress[- ]testing)\b"
                       r"|:\s*(?:evaluating|benchmarking|measuring|auditing|assessing|stress[- ]testing)\b"
                       r"|^(?:an? |the )?(?:[\w-]+ ){0,3}?(?:evaluation|benchmark|audit)s? of ")
_NOUN_T = re.compile(r":\s*(?:an? |the )?(?:[\w-]+ ){0,4}?(?:evaluation|benchmark|audit|testbed|test suite)s?\b(?! paradigms?)"
                     r"|\b(?:evaluation|audit)s? of (?:\w+ ){0,3}?(?:llms?|language models?|vlms?|mllms?|models|agents|ai)\b")
_EVAL_WORD_T = re.compile(r"\bevaluat(?:e|es|ing|ion|ions)\b|\baudit(?:s|ing)?\b|\bmeasuring\b|stress[- ]test\w*|\bassess(?:es|ing|ment)?\b")
_QUESTION_T = re.compile(r"^(?:[^:?]*: )?(?:can|do|does|are|is|how (?:well|far|good|much|reliable|robust))\b[^?]{0,40}?"
                         r"\b(?:llms?|language models?|vlms?|mllms?|lmms?|agents?|ai|chatbots?|reasoning models?|foundation models?)\b[^?]*\?")
_ABS_BENCH = re.compile(r"we (?:introduce|present|propose|release|construct|curate|build|develop)\w* (?:\w+\W+){0,6}?"
                        r"(?:benchmark|evaluation suite|evaluation framework|test suite|testbed)")


def is_evaluation(title: str, abstract: str, archetype: str) -> bool:
    if _EXCLUDE_T.search(title):
        return False
    if _BENCH_T.search(title):
        return True
    ai = _AI_OBJ.search(title + " " + abstract)
    if _STRONG_T.search(title) and ai:
        return True
    empirical = archetype in ("Empirical Study", "Benchmark / Dataset")
    if empirical and ai and _NOUN_T.search(title):
        return True
    if empirical and _AI_OBJ.search(title) and (_EVAL_WORD_T.search(title) or _QUESTION_T.search(title)):
        return True
    return (archetype == "Benchmark / Dataset" and bool(_ABS_BENCH.search(abstract))
            and len(re.findall(r"\bbenchmark", abstract)) >= 3)
