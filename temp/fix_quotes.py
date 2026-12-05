from pathlib import Path

p = Path(r"tree\RealtimePointcloud\pointcloud.py")
lines = p.read_text(encoding="utf-8").splitlines()
fixed = []
n_lead = n_tail = 0
for ln in lines:
    st = ln.lstrip()
    # 行首多余引号（后面是注释或空）
    if st.startswith("'") and (st[1:].lstrip().startswith("#") or st[1:].strip() == ""):
        ln = ln.replace("'", "", 1)
        n_lead += 1
    # 行尾多余引号（引号数量为奇数说明是残留）
    r = ln.rstrip()
    if r.endswith("'") and r.count("'") % 2 == 1:
        ln = r[:-1]
        n_tail += 1
    fixed.append(ln)
p.write_text("\n".join(fixed) + "\n", encoding="utf-8")
print(f"fixed lead={n_lead} tail={n_tail}")
