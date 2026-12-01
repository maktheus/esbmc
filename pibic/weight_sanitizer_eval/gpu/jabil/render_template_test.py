# Renderiza o template do GGUF nas configurações M0, M6 (PATCH-04) e M7, para ver o prompt exato de cada uma.
import json, sys, jinja2
src = open(sys.argv[1], encoding="utf-8").read()
def rx(m): raise Exception(m)
env = jinja2.Environment(); env.globals["raise_exception"] = rx
msgs = [{"role": "user", "content": "Oi"}]
patched = src.replace("reasoning_effort|default('xhigh')", "reasoning_effort|default('none')")
assert patched != src
open(sys.argv[2], "w", encoding="utf-8", newline="").write(patched)
res = {}
for name, t, kw in [("M0_original", src, {}), ("M6_patch04_default_none", patched, {}),
                    ("M7_kit_reasoning_effort_none", src, {"reasoning_effort": "none"}),
                    ("M7_enable_thinking_false", src, {"enable_thinking": False})]:
    try:
        res[name] = {"ok": True, "prompt": env.from_string(t).render(messages=msgs, add_generation_prompt=True, **kw)}
    except Exception as e:
        res[name] = {"ok": False, "error": str(e)}
print(json.dumps(res, indent=1, ensure_ascii=False))
