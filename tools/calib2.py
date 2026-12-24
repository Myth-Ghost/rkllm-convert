"""Calibration samples for the 4-bit methods that tune weights: the invented phone dialogues, number-heavy
one-liners and public Chinese instruction data (shibing624/alpaca-zh, CC BY 4.0), in the model's own chat format.
usage: calib2.py MODEL_DIR OUT.json [public samples]"""
import json
import random
import subprocess
import sys
import urllib.request

from transformers import AutoTokenizer

model, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 48
subprocess.run([sys.executable, "calib.py", model, "base.json"], check=True, stdout=subprocess.DEVNULL)
samples = json.load(open("base.json"))
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
rnd = random.Random(7)


def add(user, reply, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    samples.append({"input": tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), "target": reply})


SYS = "你是电话里的AI助手，替用户接打电话。说话口语化、简短。对方报的数字、时间、金额，念一遍跟对方核对。"
num = lambda k: "".join(rnd.choice("0123456789") for _ in range(k))
for i in range(12):
    p, s, m, t = "13" + num(9), rnd.choice(["SF", "YT", "JD", "ZTO"]) + num(10), rnd.randint(12, 980), rnd.choice(["上午九点半", "下午两点", "晚上七点一刻"])
    add(f"我的电话是{p}，快递单号{s}，运费{m}块，{t}送到。", f"好的，电话{p}，单号{s}，运费{m}块，{t}送到，对吗？", SYS)
for r in rnd.sample(json.loads(urllib.request.urlopen("https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_gpt4_data_zh.json").read()), 4000):
    if len(samples) >= 28 + n: break
    if 80 <= len(r["output"]) <= 500: add(r["instruction"] + ("\n" + r["input"] if r["input"] else ""), r["output"])
json.dump(samples, open(out, "w"), ensure_ascii=False)
print(len(samples), "samples,", sum(len(tok(s["input"] + s["target"])["input_ids"]) for s in samples), "tokens")
