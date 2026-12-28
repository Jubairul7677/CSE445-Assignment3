"""Build the assignment PDF from the saved result files."""
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).parent
P2 = ROOT / "problem2"
fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
for alias, file in [("Body", "DejaVuSerif"), ("Bold", "DejaVuSerif-Bold"),
                    ("Italic", "DejaVuSerif-Italic"), ("Mono", "DejaVuSansMono")]:
    pdfmetrics.registerFont(TTFont(alias, str(fonts / f"{file}.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold", italic="Italic", boldItalic="Bold")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "mathtext.fontset": "dejavuserif"})

BLUE = colors.HexColor("#1f4e79")
BODY = ParagraphStyle("b", fontName="Body", fontSize=10, leading=14, spaceAfter=6)
H1 = ParagraphStyle("h1", fontName="Bold", fontSize=14, leading=18, spaceBefore=6, spaceAfter=8,
                    textColor=BLUE, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="Bold", fontSize=11, leading=14, spaceBefore=8, spaceAfter=4,
                    textColor=BLUE, keepWithNext=1)
TITLE = ParagraphStyle("t", fontName="Bold", fontSize=16, leading=21, alignment=TA_CENTER, spaceAfter=4)
CENTER = ParagraphStyle("c", parent=BODY, alignment=TA_CENTER)
CAPTION = ParagraphStyle("cap", parent=BODY, fontName="Italic", fontSize=8.5, leading=11,
                         alignment=TA_CENTER, spaceBefore=3, spaceAfter=8)
CELL = ParagraphStyle("cell", fontName="Body", fontSize=8.5, leading=11)
HEAD = ParagraphStyle("head", parent=CELL, fontName="Bold", textColor=colors.white)
CODE = ParagraphStyle("code", fontName="Mono", fontSize=7.3, leading=9.1, spaceAfter=6)
PENDING = ParagraphStyle("p", parent=BODY, backColor=colors.HexColor("#fff3cd"), borderPadding=5,
                         spaceBefore=6, spaceAfter=10)

story = []


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def add(text, style=BODY):
    story.append(Paragraph(text, style))


def table(rows, widths, caption):
    cells = [[Paragraph(str(c), HEAD if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(cells, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), BLUE),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(KeepTogether([t, Paragraph(caption, CAPTION)]))


def picture(fig, width, caption=None):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=220, bbox_inches="tight", pad_inches=0.04)
    w, h = fig.canvas.get_width_height()
    plt.close(fig)
    buf.seek(0)
    iw, ih = plt.imread(buf).shape[1::-1]
    buf.seek(0)
    img = Image(buf, width * cm, width * cm * ih / iw)
    story.append(KeepTogether([img, Paragraph(caption, CAPTION)]) if caption else img)


def formula(tex, size=11):
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=size)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    h, w = plt.imread(buf).shape[:2]
    buf.seek(0)
    story.extend([Spacer(1, 3), Image(buf, w * 72 / 300, h * 72 / 300), Spacer(1, 7)])


# ------------------------------------------------------------------ cover lines
me = load(ROOT / "student.json")
add("CSE 445: Machine Learning, Assignment 3", TITLE)
add("Q-Learning and an Autonomous Local LLM Machine Learning Agent", CENTER)
add(f"<b>Name:</b> {escape(me['name'])} &nbsp;&nbsp; <b>Student ID:</b> {me['id']}", CENTER)
add("Section 6, Department of Electrical and Computer Engineering, North South University", CENTER)

# ------------------------------------------------------------------ Problem 1
q1 = load(ROOT / "problem1/q_learning_results.json")
A = ["UP", "DOWN", "LEFT", "RIGHT"]
S = ["(0,0)", "(0,1)", "(1,0)", "(1,1) goal"]
add("Problem 1: Q-Learning in a 2×2 GridWorld", H1)
add("(a) Definitions", H2)
add("<b>State:</b> a description of the situation the agent is in now. Here it is the cell the agent "
    "occupies, such as (0,0).")
add("<b>Action:</b> a choice the agent can make in a state. Here it is one of UP, DOWN, LEFT and RIGHT.")
add("<b>Reward:</b> the number the environment returns after an action, telling the agent how good the "
    "immediate result was. Here it is +1 for entering the goal and 0 otherwise.")
add("<b>Policy:</b> the agent's rule for choosing an action in each state, written π(s) or π(a|s). "
    "An optimal policy π* gives the highest expected discounted return from every state.")
add("(b) States, actions and Q-table size", H2)
add("There are 2 × 2 = <b>4 states</b> and <b>4 actions</b> per state, so the Q-table is <b>4 × 4</b>, "
    "or 16 entries. The goal (1,1) is terminal, so its row stays at zero and only "
    "3 × 4 = 12 entries are ever learned.")
add("(c) Q-learning update", H2)
formula(r"Q(s,a)\ \leftarrow\ Q(s,a)+\alpha\,[\,r+\gamma\,\max_{a'}Q(s',a')-Q(s,a)\,]")
table([["Term", "Role"],
       ["Q(s, a)", "Current estimate of the discounted return from taking action a in state s and acting greedily afterwards."],
       ["α (learning rate)", "Fraction of the error corrected in each update. 0 learns nothing; 1 replaces the old estimate completely."],
       ["r", "Immediate reward received for the transition."],
       ["γ (discount factor)", "Weight of future reward, from 0 to 1. With γ = 0.9, a reward one step later is worth 90% as much."],
       ["s′, a′", "The next state, and the actions available there."],
       ["max Q(s′, a′)", "Best value currently estimated for the next state. It is 0 when s′ is terminal. Using the maximum, whatever action is taken next, makes Q-learning off-policy."],
       ["r + γ max Q(s′, a′)", "TD target: a better estimate of Q(s, a) based on what just happened."],
       ["[ target − Q(s, a) ]", "TD error: how far the old estimate was from the target. It approaches 0 at convergence."]],
      [4.2, 12.3], "Table 1. Terms of the Q-learning update.")
add("The exploration rate ε is not in the equation, but it controls which action is tried: "
    "random with probability ε, greedy otherwise.")
add("(d) Implementation and results", H2)
add("The handout's picture places (0,1) above the start and (1,0) to its right, so UP changes the second "
    "coordinate and RIGHT changes the first. Settings: α = 0.1, γ = 0.9, ε = 0.1, 500 episodes, zero-initialized "
    "table, random tie-breaking, seed 42. The core of <font name='Mono' size='8.5'>problem1/q_learning.py</font> is:")
src = (ROOT / "problem1/q_learning.py").read_text()
code = src[src.index("def step("):src.index("def theoretical_q")].strip()
for part in code.split("\n\n\n"):
    story.append(Preformatted(part, CODE))
table([["State", *A]] + [[S[i], *(f"{v:.4f}" for v in row)] for i, row in enumerate(q1["q"])],
      [3.3, 2.6, 2.6, 2.6, 2.6], "Table 2. Learned Q-table after 500 episodes.")
steps = q1["steps"]
fig, ax = plt.subplots(figsize=(6.2, 2.1))
ax.plot(range(1, 501), steps, color="#9db8d2", lw=0.8, label="Steps per episode")
mov = [sum(steps[max(0, i - 24):i + 1]) / len(steps[max(0, i - 24):i + 1]) for i in range(500)]
ax.plot(range(1, 501), mov, color="#1f4e79", lw=1.6, label="Mean of last 25")
ax.axhline(2, color="#c0504d", lw=1, ls="--", label="Shortest path (2)")
ax.set(xlabel="Episode", ylabel="Steps", xlim=(1, 500), ylim=(0, max(steps) + 1))
ax.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
picture(fig, 14, "Figure 1. Steps per episode. Every episode reaches the goal, so each cumulative reward is 1.")
add(f"The average falls from {sum(steps[:100]) / 100:.2f} steps in the first 100 episodes to "
    f"{sum(steps[-100:]) / 100:.2f} in the last 100. It stays slightly above 2 because ε = 0.1 keeps "
    "causing occasional random moves.")
add("(e) Optimal policy and check against γ<super>k</super>", H2)
add("If the goal is entered after k further steps, the return is γ<super>k</super>. From (0,1) and (1,0) the goal "
    "is the next move, so k = 0 and the value is 0.9<super>0</super> = 1. From (0,0) one other move comes "
    "first, so k = 1 and the value is 0.9<super>1</super> = 0.9.")
qq = q1["q"]
table([["State", "Learned π(s)", "Optimal π*(s)", "Learned max Q", "Theory", "Match?"],
       ["(0,0)", q1["policy"]["(0, 0)"][0], "UP or RIGHT (tie)", f"{max(qq[0]):.4f}", "0.9000", "Yes"],
       ["(0,1)", q1["policy"]["(0, 1)"][0], "RIGHT", f"{max(qq[1]):.4f}", "1.0000", "Yes"],
       ["(1,0)", q1["policy"]["(1, 0)"][0], "UP", f"{max(qq[2]):.4f}", "1.0000", "Not yet"]],
      [2, 2.8, 3.8, 3, 2.2, 2.2], "Table 3. Learned policy and values compared with theory.")
add("The policy is optimal in all three states. The values on the path the agent settled on, "
    "(0,0) → (0,1) → (1,1), match theory. The value of (1,0) does not, because the greedy agent rarely goes there. "
    "Starting from zero, n updates toward a target of 1 give 1 − 0.9<super>n</super>, and the learned 0.6126 is "
    "exactly n = 9 updates.")
add(f"To confirm this is only a lack of visits, I also trained for 5000 episodes with ε = 1. All 16 entries then "
    f"matched the exact solution of the Bellman optimality equation (largest error {q1['long_error']:.0e}), "
    "including Q((1,0), UP) = 1 and Q((0,0), UP) = Q((0,0), RIGHT) = 0.9.")

# ------------------------------------------------------------------ Problem 2
bench, tools = load(P2 / "benchmark_results.json"), load(P2 / "tool_results.json")
lat, traces = load(P2 / "latency_results.json"), load(P2 / "trace_summary.json")
agent_md = P2 / "agent_benchmark_summary.md"
info = load(P2 / "agent_benchmark_info.json")
runs = [(t["trace"], t.get("model", "")) for t in traces or [] if t["status"] == "completed"]
runs += [("Benchmark", info["model"])] if info else []
other = [(name, model) for name, model in runs if model and model != "llama3.2:3b"]
fallback = (other[0][1], [name for name, _ in other]) if other else None
nice = {"svc": "SVC", "decision_tree": "Decision Tree", "random_forest": "Random Forest"}


def result(tool, dataset, **args):
    return next(t["result"] for t in tools if t["tool"] == tool and t["result"]["dataset"] == dataset
                and all(t["args"].get(k) == v for k, v in args.items()))


story.append(PageBreak())
add("Problem 2: Technical Report on the Local LLM Agent", H1)
link = escape(me["github_url"])
add(f"<b>GitHub repository:</b> <link href='{link}' color='blue'>{link}</link>" if link else
    "<b>GitHub repository:</b> link to be added", BODY if link else PENDING)
add("1. Architecture", H2)
add("The agent runs in Ubuntu on WSL2. Ollama serves the quantized model llama3.2:3b on port 11434. The Python "
    "controller sends it the prompt, runs the tool it asks for, appends the result as an Observation, and repeats "
    "until the model gives a Final Answer or the iteration limit is reached.")
fig, ax = plt.subplots(figsize=(7, 2.75))
ax.set(xlim=(0, 14), ylim=(0, 5.5))
ax.axis("off")


def box(x, y, w, h, text, fill="#e8eff7"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec="#1f4e79", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)


def arrow(a, b, text="", at=None, ha="center"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.1))
    if text:
        ax.text(*at, text, fontsize=7.3, ha=ha, va="center")


box(0.1, 3.7, 2.3, 1.2, "User query")
box(4.6, 3.7, 3.6, 1.2, "ReAct controller\nparse and check")
box(11, 3.7, 2.9, 1.2, "Ollama (WSL2)\nllama3.2:3b")
box(4.6, 0.5, 3.6, 1.2, "Tool registry\n6 Python tools")
box(11, 0.5, 2.9, 1.2, "Scikit-Learn\nand PyTorch")
box(0.1, 0.5, 2.3, 1.2, "Final Answer", "#e6f2e6")
arrow((2.4, 4.3), (4.6, 4.3))
arrow((8.2, 4.6), (11, 4.6), "Prompt + history", (9.6, 4.95))
arrow((11, 4.0), (8.2, 4.0), "Thought, Action", (9.6, 3.65))
arrow((5.7, 3.7), (5.7, 1.7), "Action\nInput", (5.55, 2.7), "right")
arrow((7.1, 1.7), (7.1, 3.7), "Observation\n(result or error)", (7.25, 2.7), "left")
arrow((8.2, 1.25), (11, 1.25))
arrow((11, 0.85), (8.2, 0.85))
arrow((4.6, 3.75), (2.4, 1.7), "Accepted", (2.9, 2.85), "right")
picture(fig, 15, "Figure 2. The ReAct controller loop.")

add("2. Tools", H2)
add("The registry keeps the handout's three baseline tools and adds three. Scaling, PCA and feature selection are "
    "refitted inside each training fold, so test data never influences them.")
rows = [["Added tool", "Method", "Iris", "Wine", "Breast cancer"]]
D = ["iris", "wine", "breast_cancer"]
for label, method, tool, args, key in [
        ("Hyperparameter tuning", "GridSearchCV, SVC", "hyperparameter_tuning", {"model_type": "svc"}, "test_accuracy"),
        ("Hyperparameter tuning", "GridSearchCV, Decision Tree", "hyperparameter_tuning", {"model_type": "decision_tree"}, "test_accuracy"),
        ("Feature reduction", "PCA, 3 components", "feature_reduction", {"method": "pca"}, "cv_mean_accuracy"),
        ("Feature reduction", "Sequential selection, 3 features", "feature_reduction", {"method": "sequential"}, "cv_mean_accuracy"),
        ("Regularized network", "BatchNorm1d, Dropout, LR scheduler", "train_pytorch_regularized", {}, "test_accuracy")]:
    rows.append([label, method] + [f"{result(tool, d, **args)[key]:.4f}" for d in D])
table(rows, [4, 5.7, 2, 2, 2.8], "Table 4. Accuracy from running each tool directly. Feature reduction shows the "
      "5-fold CV mean with logistic regression; the other rows show accuracy on a 20% test split.")
full = {d: result("feature_reduction", d, method="pca")["all_features_cv_accuracy"] for d in D}
add(f"With all features, logistic regression scores {full['iris']:.4f}, {full['wine']:.4f} and "
    f"{full['breast_cancer']:.4f}. Three PCA components keep more accuracy than three selected features on wine, "
    "but the reverse holds on breast cancer. PCA keeps the directions with most variance, and these are not always "
    "the ones that separate the classes. The network holds out a separate 20% validation split that drives the "
    "scheduler and picks the best epoch.")
rf, net = result("train_sklearn_model", "breast_cancer"), result("train_pytorch_regularized", "breast_cancer")
add(f"<b>Clinical screening example.</b> On breast cancer, Random Forest reaches {rf['test_accuracy']:.4f} test accuracy "
    f"with {rf['malignant_recall']:.4f} malignant recall; the regularized network reaches {net['test_accuracy']:.4f} "
    f"with {net['malignant_recall']:.4f}. A missed cancer costs more than a false alarm, so recall favors the network. "
    "With 42 malignant cases in the test set, though, the gap is only two patients, which is too few to be conclusive.")

add("3. Self-correction", H2)
add("When something fails, the model receives a short explanation instead of the program stopping.")
table([["Failure", "What the controller does"],
       ["Invalid parameter, shape mismatch or NaN loss", "Catches the exception, names the type of failure and returns it as an Observation, so the model can retry with corrected arguments."],
       ["Bad JSON, unknown tool or no action", "Returns the parsing problem or the list of valid tools."],
       ["Answer written before the tool has run", "Discards the invented text and keeps only the action."],
       ["Final answer is incomplete, invents a number or draws a wrong conclusion", "Rejects the answer and says which experiment, number or conclusion is wrong."],
       ["Endless retries", "Stops at the iteration limit and reports that the task was not completed."]],
      [6, 10.5], "Table 5. Failure handling.")
add("<font name='Mono' size='8.5'>test_agent.py</font> checks each case with scripted replies in place of the LLM. "
    "This tests the controller, not the model's own reasoning.")
if traces:
    table([["Trace", "Model", "Status", "Attempts", "Steps", "Failures caught", "Mean LLM latency (s)"]] +
          [[t["trace"], t.get("model", ""), t["status"].replace("_", " "), t.get("attempts", 1), t["steps"], t["failures"], t["mean_latency_s"]] for t in traces],
          [3.6, 2.6, 2.4, 2.1, 1.4, 2, 2.4], "Table 6. Agent traces with the local LLM (last attempt of each). Full text is in problem2/execution_log.txt.")
else:
    add("<b>Agent traces:</b> pending. Run <font name='Mono' size='8.5'>bash run_all.sh</font> in WSL2 to fill this in.", PENDING)

add("A 3B model loses track over many steps, so the controller helps in three ways. After a problem or a step without "
    "progress, it names the next call still needed. After two problems in a row, it rebuilds the conversation from the "
    "finished results, so the model stops copying its own mistakes. It also rejects a final answer that contains numbers "
    "that were never measured or a conclusion that contradicts them, and lists the values from highest to lowest, "
    "because the models often misjudged which of two close decimals is larger. The traces are therefore guided rather than fully "
    "independent.")
add("<b>Known agent error:</b> in the model comparison trace, the agent wrote that the decision tree (0.9474) had a "
    "higher test accuracy than Random Forest (0.9561). That is false, and the controller did not catch it. The agent's "
    "main conclusion, that the PyTorch network has the higher malignant recall, is correct.")
if fallback:
    add(f"llama3.2:3b failed every attempt at some tasks, so the controller switched to {fallback[0]} for: "
        f"{', '.join(fallback[1])}. Failed attempts are kept in problem2/failed_attempts.txt.")

add("4. Mathematical comparison of the models", H2)
add("<b>SVC</b> finds the boundary with the widest margin while penalizing violations through C. The RBF kernel "
    "allows curved boundaries:")
formula(r"\min_{w,b,\xi}\ \frac{1}{2}\|w\|^2+C\sum_i\xi_i,\qquad y_i(w^T\phi(x_i)+b)\geq 1-\xi_i,\ \ \xi_i\geq 0,"
        r"\qquad K(x,x')=e^{-\gamma\|x-x'\|^2}", 9.5)
add("<b>A decision tree</b> chooses the split that most reduces Gini impurity. It is easy to read, but small data "
    "changes can alter it. <b>A random forest</b> averages B trees with variance σ² and pairwise correlation ρ, "
    "which lowers the variance:")
formula(r"G=1-\sum_k p_k^2,\qquad \mathrm{Var}(\mathrm{forest})=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2", 10)

add("5. Benchmark and statistical analysis", H2)
add("Each model is scored on the same five stratified folds. The table gives the mean, the sample standard deviation "
    "(n − 1 = 4 in the denominator) and a 95% t-interval for the mean:")
formula(r"\bar{a}=\frac{1}{5}\sum_i a_i,\qquad s=\sqrt{\frac{1}{4}\sum_i(a_i-\bar{a})^2},\qquad"
        r"\bar{a}\pm 2.776\,\frac{s}{\sqrt{5}}", 10)
table([["Dataset", "Algorithm", "CV mean", "CV std", "95% interval (±)"]] +
      [[r["dataset"], nice[r["algorithm"]], f"{r['cv_mean']:.4f}", f"{r['cv_std']:.4f}",
        f"{r['ci95_half_width']:.4f}"] for r in bench["rows"]],
      [3, 4.2, 2.8, 2.8, 3.5], "Table 7. Reference benchmark, run directly without the LLM.")
table([["Dataset", "Comparison", "Mean difference", "t", "p"]] +
      [[t["dataset"], f"{nice[t['pair'][0]]} − {nice[t['pair'][1]]}", f"{t['mean_diff']:+.4f}".replace("-", "−"),
        f"{t['t']:.2f}".replace("-", "−"), f"{t['p']:.3f}"] for t in bench["tests"]],
      [2.6, 6, 3.4, 2, 2], "Table 8. Paired t-tests on fold accuracies with the Nadeau–Bengio correction for "
      "overlapping training sets.")
add("<b>Iris:</b> SVC has the highest mean, but the three models are within 0.014 of each other and no difference is "
    "significant. The simplest model, a decision tree, is a reasonable choice.")
add("<b>Wine:</b> SVC and Random Forest are about equal and both beat the single tree by roughly 10 points. With three "
    "tests per dataset, the Bonferroni threshold is 0.05 / 3 = 0.017. Random Forest against the tree passes it "
    "(p = 0.011); SVC against the tree does not (p = 0.043), so that evidence is weaker.")
add("<b>Variance:</b> on wine, the forest's standard deviation (0.0238) is well below the tree's (0.0421), which fits "
    "the variance formula above. Five folds give a rough estimate only, and the t-intervals are approximate because "
    "the folds share training data.")
if agent_md.exists():
    lines = agent_md.read_text(encoding="utf-8").splitlines()
    grid = [[escape(c.strip().replace("**", "")) for c in l.strip().strip("|").split("|")]
            for l in lines if l.strip().startswith("|") and set(l) - set("|-: ")]
    width = max(map(len, grid), default=1)
    grid = [r + [""] * (width - len(r)) for r in grid]
    table(grid, [16 / width] * width, f"Table 9. Summary table written by the agent itself ({info['model'] if info else 'llama3.2:3b'}).")
    rest = " ".join(l.strip() for l in lines if l.strip() and not l.strip().startswith("|"))
    if rest:
        add(f"<b>Agent's comments, unedited:</b> {escape(rest)}")
        if "variance" in rest.lower():
            add("<b>My note:</b> the agent uses the word variance loosely. The spread across folds is the CV std column. "
                "On wine it is largest for the decision tree, and the wine models also differ most in their means.")
else:
    add("<b>Agent-written benchmark table:</b> pending the WSL2 run.", PENDING)

add("6. WSL2 LLM latency", H2)
if lat:
    e = lat["environment"]
    add(escape(f"Measured on {e['cpu']}, GPU: {e['gpu']}, kernel {e['kernel']}, {e['ollama'].replace(' version is', '')}, model {e['model']} "
               f"({e['quantization']}). Loading the model for the warm-up call took {lat['first_load_s']} s."))
    table([["Prompt", "Runs", "Mean total (s)", "Std (s)", "Before first token (s)", "Tokens/s"]] +
          [[r["prompt"], r["runs"], r["mean_s"], r["std_s"], r["time_before_first_token_s"], r["tokens_per_s"]]
           for r in lat["rows"]], [2.6, 1.8, 3.2, 2.2, 4.2, 2.4], "Table 10. Response time by prompt type.")
    add("Total time is roughly the time before the first token plus output tokens divided by tokens per second. "
        "Longer answers therefore take longer, and each agent step also adds history that must be processed.")
else:
    add("<b>Latency results:</b> pending. They depend on the computer, so they must be measured in WSL2 with "
        "<font name='Mono' size='8.5'>bash run_all.sh</font>.", PENDING)

add("7. Conclusion", H2)
add("Separating reasoning from computation keeps the results trustworthy: the model decides what to run, tested Python "
    "tools produce the numbers, and the controller checks benchmark answers against them. SVC and Random Forest are the "
    "strongest choices on wine, while iris does not separate the three models.")
add("References and acknowledgement", H2)
for ref in [
        "S. Raschka, Y. Liu and V. Mirjalili, <i>Machine Learning with PyTorch and Scikit-Learn</i>, Packt, 2022.",
        "R. S. Sutton and A. G. Barto, <i>Reinforcement Learning: An Introduction</i>, 2nd ed., MIT Press, 2018.",
        "C. J. C. H. Watkins and P. Dayan, “Q-learning,” <i>Machine Learning</i>, 8, 279–292, 1992.",
        "S. Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” ICLR, 2023.",
        "C. Nadeau and Y. Bengio, “Inference for the Generalization Error,” <i>Machine Learning</i>, 52, 239–281, 2003.",
        "CSE 445 Assignment 3 handout, North South University, Fall 2025 (baseline tools and controller)."]:
    add("• " + ref, ParagraphStyle("r", parent=BODY, fontSize=9, leading=12, spaceAfter=2, leftIndent=10, firstLineIndent=-10))
story.append(Spacer(1, 5))
add("AI assistants (ChatGPT and Claude) were used to help write the code and this report.")


def footer(canvas, doc):
    canvas.setFont("Body", 8)
    canvas.drawString(2.2 * cm, 1.1 * cm, f"{me['name']}, {me['id']}")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.1 * cm, f"Page {doc.page}")


target = ROOT / f"CSE445_Assignment3_{me['id']}.pdf"
SimpleDocTemplate(str(target), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.9 * cm, title="CSE 445 Assignment 3", author=me["name"]
                  ).build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", target.name)
