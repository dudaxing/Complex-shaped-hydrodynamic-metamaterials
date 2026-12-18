# Frozen V6 Geometry & Reference Modules (`38a13bf`)

These four read-only modules are verbatim copies from sibling branch `v6-tomas-supershapes` at commit `38a13bf75838086cfc32d3edddf1dfb49212e1e2`. They are vendored here (~214 KB total) so that `main` and its complete unit test suite run standalone (including from a single-branch clone or GitHub ZIP download) without requiring `v6-tomas-supershapes` Git objects in `.git`.

Do not edit these files; `verification/study_lattice_mfdco.py` verifies their SHA-256 digests before loading:

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `study_v6_tomas_micro.py` | 69,549 | `374fa122a34779fd7904442fbb9c10ce276efea44b59532a2ec2c4f2c69ffd07` |
| `study_v6_tomas_macro.py` | 49,102 | `291820eba945c6d87c4bcd686657f637d27d58aa1cfa113561161799e8207693` |
| `study_ellipse_reachability.py` | 79,773 | `e567861ed81f5e0ec93e03bf75695e3b0a76af394e5d7dde79b26946242e48ee` |
| `study_capstone_paper_vs_current.py` | 20,824 | `4d05178d49fbb570d74f488978f2570ce417d33b851e7391bdecbbd8378bba4e` |

To rebuild the full 100,741-row multi-topology Stokes catalog from scratch (requiring ~48 MB of raw `.npz` catalog archives not vendored into `main`), fetch the sibling branch once:

```bash
git fetch origin v6-tomas-supershapes
```
