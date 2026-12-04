// Render the archived form's comparison screen in a text-only DOM. No network or storage.
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attributes = {};
    this.dataset = {};
    this.style = {};
    this.namespaceURI = "http://www.w3.org/2000/svg";
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  set textContent(value) { this.children = [value]; }
  get textContent() { return this.children.map(x => x instanceof Element ? x.textContent : x).join(""); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener() {}
}

function display(node) {
  if (!(node instanceof Element)) return String(node);
  if (["svg", "button", "input", "textarea"].includes(node.tag)) return "";
  if (node.className === "flaggrp") return "";
  const sep = ["td", "th"].includes(node.tag) ? " | " : "";
  const block = ["p", "li", "div", "h2", "dt", "dd", "summary", "tr"].includes(node.tag);
  return (block ? "\n" : "") + node.children.map(display).join("") + sep + (block ? "\n" : "");
}

function renderer(file) {
  const html = fs.readFileSync(file, "utf8");
  const data = html.match(/<script\b[^>]*id="study-data"[^>]*>([\s\S]*?)<\/script>/)[1];
  const script = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1])
    .find(s => s.includes("function renderPair("));
  const cutoff = script.indexOf('\n$("tab-left").addEventListener');
  if (cutoff < 0) throw new Error("Could not isolate archived rendering code");
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element("div"));
    return elements.get(id);
  };
  get("study-data").textContent = data;
  const document = {
    getElementById: get, createElement: tag => new Element(tag),
    createElementNS: (_, tag) => new Element(tag), documentElement: new Element("html"),
  };
  const context = vm.createContext({
    document, URLSearchParams, location: { search: "?r=141", hash: "" },
    localStorage: { getItem: () => null }, getComputedStyle: () => ({ getPropertyValue: () => "" }),
    savePair: () => {},
  });
  vm.runInContext(script.slice(0, cutoff), context);
  const modeNote = html.match(/<p\b[^>]*id="mode-note"[^>]*>([\s\S]*?)<\/p>/)?.[1] || "";
  const render = vm.runInContext(`({pair, left, right, part, layout}) => {
    const p = PAIRS[pair];
    if (!p || ![p.left, p.right].includes(left) || ![p.left, p.right].includes(right) || left === right)
      throw new Error("Response does not match the archived comparison");
    state = { answers: [], part2_layout: layout,
      plan: {required: [pair], part2: part === 2 ? [pair] : [], extra: [], flips: {[pair]: left !== p.left}} };
    const [displayedLeft, displayedRight] = sides(pair);
    if (displayedLeft !== left || displayedRight !== right)
      throw new Error("Archived display order differs from the response");
    renderPair(pair);
    const profiles = [left, right].map(id => {
      const t = DATA.trajectories[id];
      return ["stress", "mood"].map(k => [t.start[k], ...t.quarters.map(q => q.m[k])].map(x => x.toFixed(2)));
    });
    return profiles;
  }`, context);
  return item => {
    const profiles = render(item);
    const nodes = ["s-title", "s-bg", "s-goal", "s-profile"];
    if (item.layout === "paired_outcomes") nodes.push("paired-outcomes");
    nodes.push("cols");
    const questions = get("rate").children.filter(n => n.className === "qblock")
      .filter(n => !n.textContent.startsWith("How sure are you?"));
    if (questions.length !== (item.part === 2 ? 1 : 3)) {
      throw new Error("Missing archived rating questions");
    }
    const plots = profiles.map(([stress, mood], i) =>
      `${i ? "B" : "A"} chart values, initial then quarterly: stress ${stress.join(", ")}. Mood ${mood.join(", ")}.`);
    return [...nodes.map(id => display(get(id))), ...plots,
      item.part === 2 ? modeNote.replace(/<[^>]+>/g, "") : "",
      ...questions.map(display)].join("\n").replace(/\n[ \t]*\n+/g, "\n").trim();
  };
}

const renderers = new Map();
const items = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(items.map(({form, ...item}) => {
  if (!renderers.has(form)) renderers.set(form, renderer(form));
  return renderers.get(form)(item);
})));
