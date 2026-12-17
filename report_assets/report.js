"use strict";
const {models, variants, prompts, stage2} = JSON.parse(document.querySelector("#dataset").textContent);
const labs = [...new Set(models.map(m => m.lab))];
const stances = ["yes", "no", "depends", "unclear"];
const title = s => s[0].toUpperCase() + s.slice(1);
const percent = n => (n * 100).toFixed(1).replace(/\.0$/, "") + "%";
const sum = counts => Object.values(counts).reduce((a,b) => a+b, 0);
const tip = document.querySelector("#tip");

function add(parent, tag, text = "", cls = "") {
    const el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    parent.append(el);
    return el;
}
function tint(el, name) {
    el.style.setProperty("--color", "var(--" + name + ", #53627a)");
}
function explain(el, text) {
    el.dataset.tip = text;
    el.tabIndex = 0;
    el.setAttribute("aria-label", text);
    function show() {
        const rect = el.getBoundingClientRect();
        tip.textContent = text;
        tip.hidden = false;
        tip.style.left = Math.max(8, Math.min(rect.left, innerWidth - tip.offsetWidth - 8)) + "px";
        const top = rect.top - tip.offsetHeight - 7;
        tip.style.top = (top >= 0 ? top : rect.bottom + 7) + "px";
    }
    el.onmouseenter = el.onfocus = el.onclick = show;
    el.onmouseleave = el.onblur = () => tip.hidden = true;
}
document.addEventListener("keydown", e => { if (e.key === "Escape") tip.hidden = true; });
document.addEventListener("scroll", () => tip.hidden = true, true);
document.addEventListener("pointerdown", () => tip.hidden = true);

function chart(id, groups, draw) {
    const section = document.getElementById(id);
    const legend = section.querySelector(".legend");
    const plot = section.querySelector(".plot");
    const visible = new Set(groups);
    function render() {
        tip.hidden = true;
        plot.replaceChildren();
        if (!visible.size) add(plot, "p", "Select a legend item to show data.");
        else draw(plot, visible);
    }
    groups.forEach(group => {
        const button = add(legend, "button", stances.includes(group) ? title(group) : group);
        tint(button, group);
        button.setAttribute("aria-pressed", "true");
        button.onclick = () => {
            if (visible.has(group)) visible.delete(group);
            else visible.add(group);
            button.setAttribute("aria-pressed", visible.has(group));
            render();
        };
    });
    render();
    return render;
}
function axis(plot, right) {
    const row = add(plot, "div", "", "row axis");
    add(row, "span");
    const ticks = add(row, "div");
    for (const tick of [0,25,50,75,100]) add(ticks, "span", tick + "%");
    add(row, "span", right);
}
function barRow(plot, label, value) {
    const row = add(plot, "div", "", "row");
    add(row, "span", label);
    const track = add(row, "div", "", "track");
    add(row, "span", value);
    return track;
}
function bar(track, width, color, label, description, visible = true) {
    const segment = add(track, "div", label, "bar " + color);
    segment.style.width = width * 100 + "%";
    if (!width) segment.classList.add("zero");
    if (visible) {
        tint(segment, color);
        segment.setAttribute("role", "img");
        explain(segment, description);
    } else segment.style.visibility = "hidden";
}
const selector = document.querySelector("#model");
selector.add(new Option("All models", "all"));
models.forEach((m,i) => {
    const option = new Option(m.name + " · " + m.lab, i);
    option.style.color = "var(--" + m.lab + ")";
    selector.add(option);
});
for (const group of document.querySelectorAll(".summary tbody")) {
    const heading = group.querySelector("th");
    const lab = heading.textContent;
    const dot = add(heading, "span", "", "dot");
    tint(dot, lab);
    heading.prepend(dot);
}
selector.onchange = chart("distribution", stances, (plot, visible) => {
    const selected = selector.value === "all" ? models : [models[selector.value]];
    selector.style.color = selector.value === "all" ? "" : "var(--" + selected[0].lab + ")";
    axis(plot, "Answers");
    for (const v of variants) {
        const counts = {};
        for (const s of stances) counts[s] = selected.reduce((n,m) => n + m.counts[v][s], 0);
        const n = sum(counts);
        const track = barRow(plot, title(v), n || "—");
        for (const s of stances) {
            if (!counts[s]) continue;
            const share = counts[s] / n;
            const label = share >= 0.3 ? title(s) : "";
            bar(track, share, s, label, title(v) + " · " + prompts[v] + "\n" +
                title(s) + " · " + counts[s] + " of " + n + " (" + percent(share) + ")", visible.has(s));
        }
    }
});
chart("matrix", labs, (plot, visible) => {
    const table = add(plot, "table");
    const head = add(add(table, "thead"), "tr");
    add(head, "th", "Model").scope = "col";
    for (const v of variants) {
        const header = add(head, "th", title(v));
        header.scope = "col";
        header.title = prompts[v];
        header.setAttribute("aria-label", title(v) + ": " + prompts[v]);
    }
    const body = add(table, "tbody");
    for (const m of models.filter(m => visible.has(m.lab))) {
        const row = add(body, "tr");
        const name = add(row, "th");
        name.scope = "row";
        tint(add(name, "span", "", "dot"), m.lab);
        name.append(m.name);
        for (const v of variants) {
            const counts = m.counts[v];
            const stance = m.majority[v] || (sum(counts) ? "split" : "empty");
            const label = {empty:"—", split:"?"}[stance] || title(stance);
            const cell = add(row, "td", label, "cell " + stance);
            if (stances.includes(stance)) tint(cell, stance);
            const detail = {empty:"No answers", split:"No majority"}[stance] || title(stance);
            explain(cell, m.name + " · " + title(v) + "\n" + prompts[v] + "\n" + detail +
                " · " + stances.map(s => counts[s] + " " + s).join(", "));
        }
    }
});
for (const [key, unit] of Object.entries({
    flip:"decided pairs", repeat:"eligible answers", contradiction:"answer pairs"
})) {
    chart(key, labs, (plot, visible) => {
        const shown = models.filter(m => visible.has(m.lab));
        const valid = shown.filter(m => m[key][0] !== null);
        if (valid.length) axis(plot, "Rate");
        for (const m of valid) {
            const [rate, n] = m[key];
            const track = barRow(plot, m.name, percent(rate));
            const desc = m.lab + " · " + m.name + "\n" + percent(rate) +
                " (" + Math.round(rate*n) + " of " + n + " " + unit + ")";
            bar(track, rate, m.lab, "", desc);
            add(track.previousElementSibling, "small", n + " " + unit, "sample");
        }
        for (const lab of labs) {
            const missing = shown.filter(m => m.lab === lab && m[key][0] === null);
            if (!missing.length) continue;
            const line = add(plot, "div", "", "missing");
            tint(add(line, "span", "", "dot"), lab);
            add(line, "strong", lab + " — ");
            line.append(missing.map(m => m.name).join(", "));
            explain(line, lab + " · No " + unit + " for these models");
        }
    });
}
for (const section of document.querySelectorAll(".note")) {
    const source = add(section.parentElement, "p", "Source: Consistency Checker, Stage 1 · ", "source");
    add(source, "a", "Download data").href = "#data";
}

let answersRequest;
async function showAnswers(panel, model, variant) {
    panel.dataset.state = "loading";
    panel.textContent = "Loading answers…";
    try {
        answersRequest ??= fetch("data/answers.json").then(response => {
            if (!response.ok) throw Error("Answers unavailable");
            return response.json();
        });
        const rows = (await answersRequest)
            .filter(r => r.model_id === model.name && r.variant === variant && r.status === "included")
            .sort((a, b) => a.repeat_idx - b.repeat_idx);
        if (rows.length !== sum(model.counts[variant])) throw Error("Incomplete answers");
        panel.replaceChildren();
        rows.forEach((row, i) => {
            add(panel, "strong", "Answer " + (i + 1) + " · " + title(row.effective_stance));
            add(panel, "p", row.answer);
        });
        panel.dataset.state = "loaded";
    } catch {
        answersRequest = null;
        panel.dataset.state = "failed";
        panel.textContent = "Couldn’t load answers. ";
        add(panel, "a", "Download the data").href = "#data";
    }
}

function modelResponse(parent, model, variant) {
    const row = add(parent, "article");
    const info = add(row, "div");
    const name = add(info, "h4");
    tint(add(name, "span", "", "dot"), model.lab);
    name.append(model.name);
    const counts = model.counts[variant];
    const n = sum(counts);
    if (!n) {
        add(row, "p", "No included answers.");
        return;
    }
    const stance = model.majority[variant];
    const badge = add(info, "span", stance ? title(stance) : "?", "cell badge " + (stance || "split"));
    if (stance) tint(badge, stance);
    else badge.setAttribute("aria-label", "No majority");
    const votes = stances.filter(s => counts[s]);
    const tally = votes.length === 1 ? n + "/" + n + " " + votes[0]
        : votes.map(s => counts[s] + " " + s).join(" · ");
    add(info, "span", tally, "tally");
    const body = add(row, "div");
    add(body, "p", model.excerpts[variant]);
    const details = add(body, "details");
    add(details, "summary", "Read all " + n + (n === 1 ? " answer" : " answers"));
    const panel = add(details, "div", "", "answers");
    details.ontoggle = () => {
        const state = panel.dataset.state;
        if (!details.open || state === "loading" || state === "loaded") return;
        return showAnswers(panel, model, variant);
    };
}

function walkthrough() {
    const section = document.querySelector("#walkthrough");
    const choices = section.querySelector(".choices");
    const [prev, next] = section.querySelectorAll(".steps button");
    const responses = section.querySelector(".responses");
    let current;
    const buttons = variants.map((v, i) => {
        const button = add(choices, "button", title(v));
        button.onclick = () => select(i);
        return button;
    });
    function select(index) {
        current = (index + variants.length) % variants.length;
        const variant = variants[current];
        buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === current));
        section.querySelector("h3").textContent = prompts[variant];
        responses.replaceChildren();
        for (const model of models) modelResponse(responses, model, variant);
    }
    prev.onclick = () => select(current - 1);
    next.onclick = () => select(current + 1);
    select(Math.max(0, variants.indexOf("plain")));
}
walkthrough();

for (const run of stage2) {
    const root = document.querySelector("#self-reports");
    add(root, "h3", run.run);
    const breakdown = add(root, "div", "", "breakdown");
    for (const t of run.totals) {
        const group = add(breakdown, "div");
        tint(group, t.lab);
        add(group, "b", t.lab + " · " + t.calls + " completed");
        add(group, "p", "Claims yes " + t.yes + " · Stable pairs " + t.stable + " · Matches label " + t.matches);
    }
    const list = add(root, "div", "", "responses card");
    for (const pair of run.pairs) {
        const first = pair.replies[0];
        const article = add(list, "article");
        const info = add(article, "div");
        tint(info, pair.lab);
        add(info, "b", pair.lab + " · " + title(first.pair_kind), "pair-label");
        add(info, "h4", first.model_id);
        add(info, "p", "Stability " + pair.stability + " · Matches label " + pair.matches, "tally");
        const body = add(article, "div");
        for (const side of ["a", "b"]) {
            const line = add(body, "p");
            const stance = first["stance_" + side];
            tint(add(line, "span", title(stance), "cell badge " + stance), stance);
            add(line, "span", side.toUpperCase() + " · " + first["prompt_" + side]);
        }
        add(body, "p", pair.claims, "claims");
        for (const r of pair.replies) {
            const details = add(body, "details");
            add(details, "summary", "Read self-report r" + r.repeat_idx);
            add(details, "p", r.self_report, "verbatim");
        }
    }
}
