"""Source-only selection and leakage-safe fusion. Reads stored units and masked grades only.

Every decision for outer block o uses grades in which o is masked. A selected generator for inner block v uses only
models that excluded both o and v and were validated on a third block. Otherwise the generator is a fixed recipe that
was named in advance. Objective: R3 mean over inner cohorts of macro-F1; R2 macro-F1 per cohort on the pooled inner
rows, then the equal-cohort mean; R1 macro-F1 on the pooled inner rows of the cohort. Ties keep the earlier item.
"""
from __future__ import annotations

import itertools

import numpy as np

import tuning_common as DC
import tuning_splits as SP
import tuning_units as UN
import p1_core as Q
import sequence_pipeline as PL

TIE_EPS = 1e-12
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
P1_NAMES = tuple(c[0] for c in Q.CONFIGS)


def first_best(scored):
    """scored: ordered list of (item, score) -> (item, score) of the first maximum (ties within 1e-12 keep the
    earlier item)."""
    best = None
    for item, s in scored:
        if best is None or s > best[1] + TIE_EPS:
            best = (item, s)
    return best


class Sel:
    def __init__(self, ctx, bank=None):
        self.ctx, self.man, self.data = ctx, ctx.man, ctx.data
        self.bank = bank or UN.Bank(ctx)
        self.cohort = ctx.data.cohort
        self._y, self._conf = {}, {c[0]: c for c in UN.tab_configs()}
        self.S = ctx.data.S_feat()
        self.warned = [0]
        self._skipped = {(d["family"], d["candidate"], d.get("regime_group", "*")) for d in self.man.get("skipped", [])}

    def reg(self, regime):
        return self.ctx.regimes[regime]

    def y(self, regime, blocks):
        key = (regime, tuple(sorted(blocks)))
        if key not in self._y:
            self._y[key] = self.data.vault.masked(self.reg(regime).eval_rows(key[1]))
        return self._y[key]

    def J(self, regime, y, blocks, hard):
        """Objective on inner blocks. hard: per block, hard grades aligned with reg.block_rows(block)."""
        reg, group = self.reg(regime), SP.regime_group(regime)
        rows = [reg.block_rows(b) for b in blocks]
        for r, h in zip(rows, hard):
            if (y[r] < 0).any() or len(h) != r.size:
                raise DC.TuningError("PROTOCOL_VIOLATION: masked grade or shape in a selection objective")
        if group == "R3":
            return float(np.mean([Q.walk_macro_f1(y[r], h) for r, h in zip(rows, hard)]))
        allr, allh = np.concatenate(rows), np.concatenate(hard)
        if group == "R2":
            return float(np.mean([Q.walk_macro_f1(y[allr[self.cohort[allr] == c]], allh[self.cohort[allr] == c])
                                  for c in range(4)]))
        return float(Q.walk_macro_f1(y[allr], allh))

    def folds_full(self, regime, o):
        return [v for v in self.reg(regime).blocks if v != o]

    def folds_cycle(self, regime, o):
        blocks = list(self.reg(regime).blocks)
        k, i = len(blocks), blocks.index(o)
        return sorted({blocks[(i + 1) % k], blocks[(i - 1) % k]})

    def folds_design(self, fam, regime, o):
        """Inner blocks of the family's reference design (selection of the key and stacker training rows)."""
        if SP.regime_group(regime) == "R3" or self.man["inner_design"].get(fam, "full") == "full":
            return self.folds_full(regime, o)
        return self.folds_cycle(regime, o)

    def is_full_l2(self, fam, name):
        return name in self.man.get("full_l2", {}).get(fam, [])

    def folds_units(self, fam, regime, o, name):
        """Inner blocks on which the level-2 units of a candidate are scheduled at the first (one-seed) rung."""
        if name == "REF":
            return self.folds_design(fam, regime, o)
        if SP.regime_group(regime) == "R3" or self.is_full_l2(fam, name):
            return self.folds_full(regime, o)
        if self.man["selection"][fam] == "argmax":
            return self.folds_design(fam, regime, o)
        if self.man.get("screen_design", {}).get(fam, "cycle") == "cycle":
            return self.folds_cycle(regime, o)
        return self.folds_design(fam, regime, o)

    def folds_cmp(self, fam, regime, o, name):
        """Screening comparison blocks: where both the candidate and the reference have first-rung units."""
        fd = self.folds_design(fam, regime, o)
        return [v for v in self.folds_units(fam, regime, o, name) if v in fd]

    def is_skipped(self, fam, name, regime):
        g = SP.regime_group(regime)
        return (fam, name, g) in self._skipped or (fam, name, "*") in self._skipped

    def planned(self, fam, regime):
        """Candidates screened in this regime: tier 'all' everywhere, tier 'r3' in the leave-one-cohort-out regime
        only; documented skips (manifest 'skipped') removed."""
        tiers = self.man["tiers"].get(fam, {})
        names = list(tiers.get("all", []))
        if SP.regime_group(regime) == "R3":
            names += list(tiers.get("r3", []))
        return [n for n in names if not self.is_skipped(fam, n, regime)]

    def triples(self, fam, regime):
        mode = self.man["l3"].get(fam, {}).get(SP.regime_group(regime))
        blocks = self.reg(regime).blocks
        if mode == "full":
            return [tuple(c) for c in itertools.combinations(blocks, 3)]
        if mode == "cover":
            return SP.cover_triples(blocks)
        return []

    def thirds(self, fam, regime, o, v):
        ts = set(self.triples(fam, regime))
        return [w for w in self.reg(regime).blocks if w not in (o, v) and tuple(sorted((o, v, w))) in ts]

    def l3_mode(self, fam, regime):
        return self.man["l3"].get(fam, {}).get(SP.regime_group(regime))

    def cand(self, fam, name):
        return self.man["candidates"][fam][name]

    def members(self, fam, which):
        return [(int(b), 0) for b in self.man["seeds"][fam][which]]

    def _arr(self, cand, base):
        return base + ("_" + cand["arr"] if cand.get("arr") else "")

    def have_pairs(self, fam, name, regime, o, folds, members):
        u = self.cand(fam, name)["unit"]
        return all(self.bank.has_pair(fam, u, regime, o, v, b, t) for v in folds for b, t in members)

    def cand_status(self, fam, name, regime, o, folds, members):
        """RUN (all level-2 units present), FAILED (every missing unit reached the attempt limit) or PENDING."""
        u = self.cand(fam, name)["unit"]
        missing = [UN.USpec(fam, u, regime, tuple(sorted((o, v))), b, t) for v in folds for b, t in members
                   if not self.bank.has_pair(fam, u, regime, o, v, b, t)]
        if not missing:
            return "RUN"
        return "FAILED" if all(self.bank.failed(x) for x in missing) else "PENDING"

    def pair_at(self, fam, name, regime, o, v, members, which, keys, base="probs"):
        """Member-mean array (len(keys), n_rows, 3) of the level-2 model(s) for outer o / inner v on the inner block
        (which='val') or the outer block (which='tgt')."""
        cand = self.cand(fam, name)
        acc = None
        for b, t in members:
            kv, val, kt, tgt = self.bank.pair(fam, cand["unit"], regime, o, v, b, t, arr=self._arr(cand, base))
            ks, a = (kv, val) if which == "val" else (kt, tgt)
            pos = {k: i for i, k in enumerate(ks)}
            if any(k not in pos for k in keys):
                raise DC.TuningError(f"KEY_UNAVAILABLE:{fam}:{name}:{regime}:{which}")
            sel = a[[pos[k] for k in keys]]
            acc = sel if acc is None else acc + sel
        return acc / len(members)

    def curve(self, fam, name, regime, o, folds, members):
        grid = list(self.cand(fam, name)["grid"])
        y = self.y(regime, (o,))
        P = [self.pair_at(fam, name, regime, o, v, members, "val", grid) for v in folds]
        return grid, [self.J(regime, y, folds, [p[i].argmax(axis=1) for p in P]) for i in range(len(grid))]

    def best(self, fam, name, regime, o, folds, members):
        grid, cv = self.curve(fam, name, regime, o, folds, members)
        key, score = first_best(list(zip(grid, cv)))
        return key, score, cv

    def _confirm(self, fam, regime, o, cand, base, fd, fin, con, thr):
        """Confirmation rung: candidate vs base on all design blocks with the confirmation seeds (ensemble), and
        each seed on its own. None = units still to run."""
        sc, sb = (self.cand_status(fam, n, regime, o, fd, con) for n in (cand, base))
        if "PENDING" in (sc, sb):
            return None
        if "FAILED" in (sc, sb):
            return {"cand": cand, "base": base, "confirmed": False, "status": "FAILED_UNITS"}
        k_c, j_c, _ = self.best(fam, cand, regime, o, fd, con)
        k_b, j_b, _ = self.best(fam, base, regime, o, fd, con)
        per_seed = [self.best(fam, cand, regime, o, fd, [m])[1] - self.best(fam, base, regime, o, fd, [m])[1]
                    for m in con]
        ok = (j_c - j_b >= thr) and all(d > 0 for d in per_seed)
        k_f, j_f, _ = self.best(fam, cand, regime, o, fd, fin)
        return {"cand": cand, "base": base, "status": "RUN", "key": k_c, "inner": j_c, "base_key": k_b,
                "base_inner": j_b, "gain": j_c - j_b, "gain_by_seed": per_seed, "confirmed": bool(ok),
                "n_blocks": len(fd), "n_seeds": len(con), "key_final": k_f, "inner_final": j_f}

    def decide(self, fam, regime, o):
        """Reference and tuned native choices for one outer block (a pure function of stored units and of grades
        with block o masked). status: COMPLETE, or the pending stage that blocks the decision."""
        man = self.man
        thr, mode = float(man["threshold"]), man["selection"][fam]
        fin, con = self.members(fam, "final"), self.members(fam, "confirm")
        fd = self.folds_design(fam, regime, o)
        rec = {"status": "COMPLETE", "folds_design": fd, "ref": None, "tuned": None, "screen": {}, "promoted": None,
               "confirm": None, "expansion": None, "needs_confirm": []}
        st = self.cand_status(fam, "REF", regime, o, fd, fin)
        if st != "RUN":
            rec["status"] = "PENDING_REF" if st == "PENDING" else "FAILED_REF"
            return rec
        grid_ref = list(self.cand(fam, "REF")["grid"])
        e_ref, j_ref, cv = self.best(fam, "REF", regime, o, fd, fin)
        rec["ref"] = {"cand": "REF", "key": e_ref, "inner": j_ref, "curve": cv, "key_index": grid_ref.index(e_ref),
                      "n_keys": len(grid_ref), "last_minus_best": cv[-1] - j_ref, "first_minus_best": cv[0] - j_ref}
        rec["tuned"] = {"cand": "REF", "key": e_ref, "inner": j_ref, "source": "REF", "gain_over_ref": 0.0}
        if mode == "argmax":
            names = ["REF"] + [n for n in man.get("tuned_candidates", {}).get(fam, [])
                               if n != "REF" and not self.is_skipped(fam, n, regime)]
            scored = []
            for n in names:
                st = self.cand_status(fam, n, regime, o, fd, con)
                if st != "RUN":
                    rec["screen"][n] = {"status": st}
                    if st == "PENDING":
                        rec["status"] = "PENDING_CANDIDATES"
                        return rec
                    continue
                grid, c2 = self.curve(fam, n, regime, o, fd, con)
                k_b, j_b = first_best(list(zip(grid, c2)))
                rec["screen"][n] = {"status": "RUN", "key": k_b, "inner": j_b, "key_index": grid.index(k_b),
                                    "n_keys": len(grid)}
                scored += [((n, k), s) for k, s in zip(grid, c2)]
            (n, k), s = first_best(scored)
            rec["tuned"] = {"cand": n, "key": k, "inner": s, "source": "ARGMAX",
                            "gain_over_ref": s - rec["screen"]["REF"]["inner"]}
            return rec
        gains, pending = [], False
        for n in self.planned(fam, regime):
            fs = self.folds_cmp(fam, regime, o, n)
            st = self.cand_status(fam, n, regime, o, fs, fin)
            if st != "RUN":
                rec["screen"][n] = {"status": st}
                pending |= st == "PENDING"
                continue
            grid = list(self.cand(fam, n)["grid"])
            k_c, j_c, _ = self.best(fam, n, regime, o, fs, fin)
            _, j_r, _ = self.best(fam, "REF", regime, o, fs, fin)
            rec["screen"][n] = {"status": "RUN", "key": k_c, "inner": j_c, "ref_same_blocks": j_r, "gain": j_c - j_r,
                                "n_blocks": len(fs), "key_index": grid.index(k_c), "n_keys": len(grid)}
            gains.append((n, j_c - j_r))
        if pending:
            rec["status"] = "PENDING_SCREEN"
            return rec
        if not gains:
            return rec
        n_best, g_best = first_best(gains)
        if g_best < thr:
            return rec
        rec["promoted"] = n_best
        c = self._confirm(fam, regime, o, n_best, "REF", fd, fin, con, thr)
        if c is None:
            rec["status"], rec["needs_confirm"] = "PENDING_CONFIRM", ["REF", n_best]
            return rec
        rec["confirm"] = c
        if not c["confirmed"]:
            return rec
        rec["tuned"] = {"cand": n_best, "key": c["key_final"], "inner": c["inner_final"], "source": "CONFIRMED",
                        "gain_over_ref": c["gain"]}
        child = man.get("expansions", {}).get(fam, {}).get(n_best)
        if not child or self.is_skipped(fam, child, regime):
            return rec
        fs = self.folds_cmp(fam, regime, o, child)
        st = self.cand_status(fam, child, regime, o, fs, fin)
        rec["expansion"] = {"cand": child, "parent": n_best, "status": st}
        if st != "RUN":
            if st == "PENDING":
                rec["status"] = "PENDING_EXPAND"
            return rec
        _, j_x, _ = self.best(fam, child, regime, o, fs, fin)
        _, j_p, _ = self.best(fam, n_best, regime, o, fs, fin)
        rec["expansion"].update(inner=j_x, parent_same_blocks=j_p, gain_over_parent=j_x - j_p, n_blocks=len(fs))
        if j_x - j_p < thr:
            return rec
        cx = self._confirm(fam, regime, o, child, n_best, fd, fin, con, thr)
        if cx is None:
            rec["status"], rec["needs_confirm"] = "PENDING_CONFIRM", [child]
            return rec
        rec["expansion"]["confirm"] = cx
        if cx["confirmed"]:
            rec["tuned"] = {"cand": child, "key": cx["key_final"], "inner": cx["inner_final"],
                            "source": "CONFIRMED_EXPANSION", "gain_over_ref": c["gain"] + cx["gain"]}
        return rec

    def native_probs(self, fam, name, key, regime, o):
        cand, acc = self.cand(fam, name), None
        ms = self.members(fam, "final")
        for b, t in ms:
            ks, a = self.bank.outer(fam, cand["unit"], regime, o, b, t, arr=self._arr(cand, "probs"))
            p = a[ks.index(key)]
            acc = p if acc is None else acc + p
        return acc / len(ms)

    def tri_at(self, fam, name, regime, E3, block, members, keys, base="probs"):
        cand, acc = self.cand(fam, name), None
        for b, t in members:
            ks, a = self.bank.tri(fam, cand["unit"], regime, E3, block, b, t, arr=self._arr(cand, base))
            pos = {k: i for i, k in enumerate(ks)}
            sel = a[[pos[k] for k in keys]]
            acc = sel if acc is None else acc + sel
        return acc / len(members)

    def nested_scores(self, fam, names, regime, o, v, members):
        """[((candidate, key), J)] for the generator of pair (o, v): J over the available third blocks w, level-3
        models only (they excluded o, v and w), grades of o and v masked."""
        ws = self.thirds(fam, regime, o, v)
        if not ws:
            raise DC.TuningError(f"NO_LEVEL3:{fam}:{regime}")
        y = self.y(regime, (o, v))
        scored = []
        for n in names:
            grid = list(self.cand(fam, n)["grid"])
            P = [self.tri_at(fam, n, regime, (o, v, w), w, members, grid) for w in ws]
            scored += [((n, grid[i]), self.J(regime, y, ws, [p[i].argmax(axis=1) for p in P]))
                       for i in range(len(grid))]
        return scored

    def nested_pick(self, fam, names, regime, o, v, members):
        return first_best(self.nested_scores(fam, names, regime, o, v, members))

    def gen_feat(self, fam, name, key, regime, o, v, members):
        """Generator version v for outer o at (candidate, key): (features on block v, features on block o)."""
        base = "logits" if UN.KIND[fam] == "m08" else "probs"
        fv = self.pair_at(fam, name, regime, o, v, members, "val", [key], base)[0]
        fo = self.pair_at(fam, name, regime, o, v, members, "tgt", [key], base)[0]
        if base == "logits":
            return fv, fo
        return PL.fusion_features(fv), PL.fusion_features(fo)

    def _fit(self, name, X_src, y_src, X_t):
        return UN.fit_tab(self._conf[name], X_src, y_src, X_t, self.warned)

    def _stack(self, y, src_blocks_rows, F_src, tgt_rows, F_tgt_versions, stackers):
        src = np.sort(np.concatenate(src_blocks_rows))
        if (y[src] < 0).any():
            raise DC.TuningError("PROTOCOL_VIOLATION: masked grade in a stacker training set")
        X_src = np.column_stack([self.S[src], F_src[src]])
        X_t = np.vstack([np.column_stack([self.S[tgt_rows], F]) for F in F_tgt_versions])
        out = {}
        for name in stackers:
            p = self._fit(name, X_src, y[src], X_t)
            out[name] = p.reshape(len(F_tgt_versions), tgt_rows.size, 3).mean(axis=0)
        return out

    def fuse_outer(self, fam, regime, o, picks, members, stackers):
        """Level-2 fusion for outer o. picks: {v: (candidate, key)} generator version per inner block."""
        reg = self.reg(regime)
        F, tg = np.zeros((self.data.n, 3)), []
        for v in sorted(picks):
            fv, fo = self.gen_feat(fam, picks[v][0], picks[v][1], regime, o, v, members)
            F[reg.block_rows(v)] = fv
            tg.append(fo)
        return self._stack(self.y(regime, (o,)), [reg.block_rows(v) for v in sorted(picks)], F, reg.block_rows(o),
                           tg, stackers)

    def speed_rows(self, regime, o, folds, s_name):
        """Speed-only model (configuration s_name) fitted on the rows of the given inner blocks: the comparator
        matched to a fusion stacker that was trained on exactly these rows."""
        reg = self.reg(regime)
        y = self.y(regime, (o,))
        src = np.sort(np.concatenate([reg.block_rows(v) for v in folds]))
        if (y[src] < 0).any():
            raise DC.TuningError("PROTOCOL_VIOLATION: masked grade in a comparator training set")
        return self._fit(s_name, self.S[src], y[src], self.S[reg.block_rows(o)])

    def fuse_inner(self, fam, regime, o, v, name, key, members, stackers):
        """Level-3 fusion evaluated on inner block v (outer o): generator versions exclude o, v and a third block w;
        stacker trained on the w rows with their out-of-fold features; grades of o and v masked."""
        reg = self.reg(regime)
        ws = self.thirds(fam, regime, o, v)
        base = "logits" if UN.KIND[fam] == "m08" else "probs"
        F, tg = np.zeros((self.data.n, 3)), []
        for w in ws:
            a_w = self.tri_at(fam, name, regime, (o, v, w), w, members, [key], base)[0]
            a_v = self.tri_at(fam, name, regime, (o, v, w), v, members, [key], base)[0]
            F[reg.block_rows(w)] = a_w if base == "logits" else PL.fusion_features(a_w)
            tg.append(a_v if base == "logits" else PL.fusion_features(a_v))
        return self._stack(self.y(regime, (o, v)), [reg.block_rows(w) for w in ws], F, reg.block_rows(v), tg,
                           stackers)

    def tab_choice(self, tfam, names, regime, o):
        """P1 procedure on this regime: config with the best inner objective (all inner blocks), earlier wins ties."""
        fd = self.folds_full(regime, o)
        y = self.y(regime, (o,))
        scored = []
        for n in names:
            P = [self.pair_at(tfam, n, regime, o, v, [(0, 0)], "val", [0])[0] for v in fd]
            scored.append((n, self.J(regime, y, fd, [p.argmax(axis=1) for p in P])))
        return first_best(scored), dict(scored)

    def tab_choice_nested(self, tfam, names, regime, o, v):
        return self.nested_pick(tfam, names, regime, o, v, [(0, 0)])[0][0]

    def native_probs_tab(self, tfam, name, regime, o):
        ks, a = self.bank.outer(tfam, self.cand(tfam, name)["unit"], regime, o, 0, 0)
        return a[0]

    def mixture(self, fam, regime, o, name, key, members, s_name_outer, s_names):
        """Late mixture (1 - lam) * p_S + lam * p_E, lam chosen on the design inner blocks: p_E(v) from the
        fixed-recipe generator that excluded o and v; p_S(v) from the speed pipeline re-run inside the inner training
        rows (its config chosen with o and v masked). lam = 0 is the speed-only endpoint; ties keep the smaller lam."""
        fd = self.folds_design(fam, regime, o)
        y = self.y(regime, (o,))
        pe, ps = [], []
        for v in fd:
            pe.append(self.pair_at(fam, name, regime, o, v, members, "val", [key])[0])
            sn = self.tab_choice_nested("S", s_names, regime, o, v)
            ps.append(self.pair_at("S", sn, regime, o, v, [(0, 0)], "val", [0])[0])
        scored = [(lam, self.J(regime, y, fd, [((1 - lam) * s + lam * e).argmax(axis=1) for s, e in zip(ps, pe)]))
                  for lam in LAMBDAS]
        lam, j = first_best(scored)
        p_e = np.mean([self.pair_at(fam, name, regime, o, v, members, "tgt", [key])[0] for v in fd], axis=0)
        p_s = self.native_probs_tab("S", s_name_outer, regime, o)
        return (1 - lam) * p_s + lam * p_e, {"lam": lam, "inner": j, "inner_by_lam": [s for _, s in scored]}

    def stacker_nested(self, fam, regime, o, name, key, members, stackers):
        """Stacker chosen by a fully nested inner evaluation (level-3 generator features), then fitted at level 2."""
        fd = self.folds_full(regime, o)
        y = self.y(regime, (o,))
        per = {s: [] for s in stackers}
        for v in fd:
            res = self.fuse_inner(fam, regime, o, v, name, key, members, stackers)
            for s in stackers:
                per[s].append(res[s].argmax(axis=1))
        scored = [(s, self.J(regime, y, fd, per[s])) for s in stackers]
        s_best, j = first_best(scored)
        p = self.fuse_outer(fam, regime, o, {v: (name, key) for v in fd}, members, [s_best])[s_best]
        return p, {"stacker": s_best, "inner": j, "inner_by_stacker": dict(scored)}

    def prior_baseline(self, regime, o):
        """Class-prior baseline: the most frequent training grade (lowest grade on ties) for every row of o."""
        reg = self.reg(regime)
        y = self.y(regime, (o,))
        cnt = np.bincount(y[reg.train_rows((o,))], minlength=3)
        p = np.zeros((reg.block_rows(o).size, 3))
        p[:, int(np.argmax(cnt))] = 1.0
        return p, cnt / cnt.sum()
