#!/usr/bin/env python3
"""
Build freeflux reaction files for the Park et al. (2019) networks.

Inputs (GibbsIT FluxML, data_sources/park2019/raw/GibbsIT/):
  ecoli_nupshift/ec_ccm.xml  E. coli: glycolysis, PPP, ED pathway (identical in the three
                             E. coli folders)
  oligomycin/ibmk_ccm.xml    iBMK cells: as E. coli without the ED pathway
  clostridia/ccell.xml       Clostridia: as iBMK without pyruvate, PYK and ribose/pyruvate inputs
A FluxML 'cfg' string lists a species' carbons and then its hydrogens (SI Table 13), as many
as the pool's C and H counts. Its symbols are case-sensitive letters, unique within a
reaction; capitals usually mark carbons, but not always (TKT2: e4p 'abcdFGHIJ'), so the
split is by count. Each reaction's symbols are re-lettered a, b, c, ... per element for
freeflux, which takes lower-case letters only. The solvent proton pool H, with inputs/outputs H_IN/H_EX, is a balanced
metabolite, as are CO2, NADH and NADPH.

Outputs, in models/park2019/<network>/:
  reactions_lumped_C.tsv, reactions_lumped_H.tsv          the paper's network with
      TKT1/TKT2/TAL as five half reactions through the enzyme-bound carriers EC2 and EC3;
      FBA stays one reaction
  reactions_elementary_C.tsv, reactions_elementary_H.tsv  as lumped, with FBA -> FBA1 + FBA2
  The two variants differ only in FBA. The paper's own network (TKT1/TKT2/TAL lumped) is
  built for the checks but not written. The _C files carry the carbon map (for [1,2-13C2]glucose), the _H files the hydrogen map
  (for [5-2H1]glucose); reactions and stoichiometry are identical. Species without atoms of
  an element are written without parentheses. EX reactions get an explicit *_out product.
  IN/EX reactions are irreversible, every other reaction is reversible (the paper fixes the
  exchange flux of IN/EX reactions at 0 and fits it for all others).
  Equivalent atoms (FluxML equiv on PYK and EDA: pyruvate's three methyl hydrogens, which
  free rotation makes indistinguishable): freeflux handles only two-fold equivalents, so
  such a reaction is written as three copies, <id>__eq1..3, whose pyruvate H strings are the
  three rotations. park_model treats the copies as one reaction and gives each a third of
  its flux, which matches the f/3 terms of the paper's EMU model (ec_ccm_H.m).

  Solvent leaks (FluxML leak on PGI, H2 of g6p, and RPI, H1 of ru5p): in a fraction L of
  the flux, that hydrogen goes to the solvent and a solvent proton takes its place. Such a
  reaction is written as <id>__retain (the normal map) and <id>__leak (the same reaction
  plus H on both sides, exchanging that one hydrogen). park_model gives them 1 - L and L of
  the reaction's fluxes and fits L, as the paper's f(PGI)*(1 - f(PGI_leak)) and
  f(PGI)*f(PGI_leak) terms do.

Checks (each raises on failure):
  - every reaction balances C and H atoms, and every species has the FluxML atom counts
  - each split reaction equals the composition of its steps, atom by atom
  - freeflux's net stoichiometric matrix (with park_model's accumulating patch) of the
    paper's network equals the paper's model.S (a .mat per network), leak columns excluded
  - the C and H files give the same matrix
  - every steady state of the paper's network maps onto a steady state of each variant

Run: uv run python data_sources/park2019/build_park_models.py
"""

import re
import sys
import tempfile
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.linalg import null_space

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
GIBBSIT = SCRIPT_DIR / "raw" / "GibbsIT"
OUT_DIR = PROJECT_DIR / "models" / "park2019"

sys.path.insert(0, str(PROJECT_DIR / "paper_scripts" / "park2019_fit"))
import park_model  # noqa: E402  (applies the freeflux stoichiometry patch)

NETWORKS = {
    "ecoli": (GIBBSIT / "ecoli_nupshift" / "ec_ccm.xml", GIBBSIT / "ecoli_nupshift" / "ec_nh4.mat"),
    "ibmk": (GIBBSIT / "oligomycin" / "ibmk_ccm.xml", GIBBSIT / "oligomycin" / "ccm_dmso.mat"),
    "clostridia": (GIBBSIT / "clostridia" / "ccell.xml", GIBBSIT / "clostridia" / "cacet.mat"),
}
NS = {"f": "http://www.13cflux.net/fluxml"}
LEAK_REACTIONS = {"PGI_leak", "RPI_leak"}

# Elementary steps: (id, reactants, products) with species as (metabolite, C atoms, H atoms).
# Carbon maps follow models/glycolysis_mech_gly3p/reactions.tsv; hydrogen maps follow SI
# Table 13. FBA_dhap is the enzyme-bound DHAP carbanion (C1-H pro-R, C3-H2): an enamine in
# class I aldolases (mammals), an enediolate in class II (E. coli FbaA); solvent protonates
# it at C1 (pro-S) in FBA2, the position the paper's lumped FBA takes from H. EC2 carries
# the C1-C2 glycolaldehyde unit (C1-H2), EC3 the C1-C3 dihydroxyacetone unit (C1-H2, C3-H).
ELEMENTARY = {
    "FBA": [
        ("FBA1", [("fbp", "abcdef", "bacdefg")], [("gap", "def", "defg"), ("FBA_dhap", "cba", "cab")]),
        ("FBA2", [("FBA_dhap", "abc", "cab"), ("H", "", "h")], [("dhap", "abc", "hcab")]),
    ],
    "TKT": [
        ("X5P_EC2", [("xu5p", "abcde", "abcdef")], [("EC2", "ab", "ab"), ("gap", "cde", "cdef")]),
        ("F6P_EC2", [("f6p", "abcdef", "abcdefg")], [("EC2", "ab", "ab"), ("e4p", "cdef", "cdefg")]),
        ("S7P_EC2", [("s7p", "abcdefg", "abcdefgh")], [("EC2", "ab", "ab"), ("r5p", "cdefg", "cdefgh")]),
        ("F6P_EC3", [("f6p", "abcdef", "abcdefg")], [("EC3", "abc", "abc"), ("gap", "def", "defg")]),
        ("S7P_EC3", [("s7p", "abcdefg", "abcdefgh")], [("EC3", "abc", "abc"), ("e4p", "defg", "defgh")]),
    ],
}
ELEMENTARY_REPLACES = {"FBA": ["FBA"], "TKT": ["TKT1", "TKT2", "TAL"]}
# The step groups each written variant splits
VARIANT_SPLITS = {"lumped": ["TKT"], "elementary": ["FBA", "TKT"]}
NEW_POOLS = {"FBA_dhap": (3, 3), "EC2": (2, 2), "EC3": (3, 3)}
# lumped reaction = steps in the lumped direction (step id, +1 forward / -1 backward)
COMPOSITIONS = {
    "FBA": [("FBA1", 1), ("FBA2", 1)],
    "TKT1": [("X5P_EC2", 1), ("S7P_EC2", -1)],
    "TKT2": [("X5P_EC2", 1), ("F6P_EC2", -1)],
    "TAL": [("S7P_EC3", 1), ("F6P_EC3", -1)],
}
INTERMEDIATES = {"FBA_dhap", "EC2", "EC3"}
# step net flux = sum(coef * net flux of the paper's reaction)
ELEMENTARY_NET = {
    "FBA1": {"FBA": 1}, "FBA2": {"FBA": 1},
    "X5P_EC2": {"TKT1": 1, "TKT2": 1}, "S7P_EC2": {"TKT1": -1}, "F6P_EC2": {"TKT2": -1},
    "S7P_EC3": {"TAL": 1}, "F6P_EC3": {"TAL": -1},
}


# ------------------------------------------------------------------ FluxML

def split_cfg(cfg, pool):
    """(carbon symbols, hydrogen symbols) of a cfg string for a pool of (nC, nH) atoms."""
    nC, nH = pool
    if len(cfg) != nC + nH or not re.fullmatch(r"[A-Za-z]*", cfg):
        raise ValueError(f"cfg {cfg!r} does not fit a pool with {nC} C and {nH} H")
    return cfg[:nC], cfg[nC:]


def read_fluxml(path):
    root = ET.parse(path).getroot()
    pools = {p.get("id"): (int(p.get("C")), int(p.get("H"))) for p in root.iterfind(".//f:pool", NS)}
    reactions = []
    for r in root.iterfind(".//f:reaction", NS):
        rid = r.get("id")
        subs = [(e.get("id"), *split_cfg(e.get("cfg"), pools[e.get("id")]))
                for e in r.iterfind("f:reduct", NS)]
        pros = [(e.get("id"), *split_cfg(e.get("cfg"), pools[e.get("id")]))
                for e in r.iterfind("f:rproduct", NS)]
        if rid.endswith("_EX"):
            if pros:
                raise ValueError(f"{rid} has products")
            pros = [(f"{m}_out", c, h) for m, c, h in subs]
        boundary = rid.endswith(("_IN", "_EX")) or rid.startswith("GLYCOGEN_IN")
        reactions.append(dict(id=rid, subs=subs, pros=pros, reversible=not boundary,
                              leak=r.get("leak"), equiv=r.get("equiv")))
    for rxn in reactions:
        for m, *_ in rxn["subs"] + rxn["pros"]:
            if m.endswith("_out"):
                pools[m] = pools[m[:-4]]
    return pools, reactions


def expand_equivalents(reactions):
    """Each reaction with equivalent product atoms (FluxML equiv) as one copy per cyclic
    rotation of those atoms. For MIDs a rotation set is as good as every permutation: each
    atom, and each pair of atoms, of the equivalent group comes from each source equally."""
    out = []
    for rxn in reactions:
        eq = rxn["equiv"]
        if not eq:
            out.append(rxn)
            continue
        hits = [i for i, (_, _, h) in enumerate(rxn["pros"]) if sorted(h) == sorted(eq)]
        if len(hits) != 1:
            raise ValueError(f"{rxn['id']}: no single product holds exactly the atoms {eq!r}")
        i = hits[0]
        m, c, h = rxn["pros"][i]
        for k in range(len(h)):
            pros = list(rxn["pros"])
            pros[i] = (m, c, h[k:] + h[:k])
            out.append(dict(rxn, id=f"{rxn['id']}{park_model.EQUIV_SEP}{k + 1}", pros=pros,
                            equiv=None))
    return out


def expand_leaks(reactions):
    """Each reaction with a solvent leak (FluxML leak = one hydrogen symbol of a reactant)
    as <id>__retain (unchanged) and <id>__leak, where that hydrogen goes to the solvent H
    and a solvent proton takes its place in the product."""
    out = []
    for rxn in reactions:
        s = rxn["leak"]
        if not s:
            out.append(rxn)
            continue
        if rxn["equiv"] or park_model.COPY_SEP in rxn["id"]:
            raise ValueError(f"{rxn['id']}: leak combined with other copies")
        held_by = [m for m, _, h in rxn["subs"] if s in h]
        dest = [i for i, (_, _, h) in enumerate(rxn["pros"]) if s in h]
        if len(held_by) != 1 or len(dest) != 1 or len(s) != 1:
            raise ValueError(f"{rxn['id']}: leak {s!r} is not one hydrogen of one reactant")
        used = {a for _, c, h in rxn["subs"] + rxn["pros"] for a in c + h}
        t = next(a for a in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if a not in used)
        pros = list(rxn["pros"])
        m, c, h = pros[dest[0]]
        pros[dest[0]] = (m, c, h.replace(s, t))
        out.append(dict(rxn, id=rxn["id"] + park_model.RETAIN, leak=None))
        out.append(dict(rxn, id=rxn["id"] + park_model.LEAK, leak=None,
                        subs=list(rxn["subs"]) + [("H", "", t)],
                        pros=pros + [("H", "", s)]))
    return out


def split_variant(reactions, groups):
    """The network with the reactions of each step group in groups replaced by its steps."""
    out = []
    for rxn in reactions:
        group = next((g for g in groups if rxn["id"] in ELEMENTARY_REPLACES[g]), None)
        if group is None:
            out.append(rxn)
        elif rxn["id"] == ELEMENTARY_REPLACES[group][0]:
            out += [dict(id=i, subs=s, pros=p, reversible=True, leak=None, equiv=None)
                    for i, s, p in ELEMENTARY[group]]
    return out


# ------------------------------------------------------------------ checks

def check_atoms(reactions, pools):
    for rxn in reactions:
        for k, element in ((1, "C"), (2, "H")):
            left = Counter("".join(s[k] for s in rxn["subs"]))
            right = Counter("".join(s[k] for s in rxn["pros"]))
            if left != right or any(v > 1 for v in left.values()):
                raise ValueError(f"{rxn['id']}: {element} atoms do not balance")
        for m, c, h in rxn["subs"] + rxn["pros"]:
            if (len(c), len(h)) != pools[m]:
                raise ValueError(f"{rxn['id']}: {m} has {len(c)} C, {len(h)} H; pool {pools[m]}")


def atom_map(subs, pros, k):
    """Product atom (metabolite, position) -> reactant atom, for element column k."""
    src = {a: (m, i) for m, *atoms in subs for i, a in enumerate(atoms[k - 1])}
    return {(m, i): src[a] for m, *atoms in pros for i, a in enumerate(atoms[k - 1])}


def composed_map(steps, k):
    maps = []
    for subs, pros in steps:
        maps.append((atom_map(subs, pros, k), {m for m, *_ in pros}))
    produced = {}
    for amap, _ in maps:
        produced.update(amap)

    def resolve(atom):
        while atom[0] in INTERMEDIATES:
            atom = produced[atom]
        return atom

    return {a: resolve(src) for a, src in produced.items() if a[0] not in INTERMEDIATES}


def check_compositions(lumped, elementary):
    lumped = {r["id"]: r for r in lumped}
    elem = {r["id"]: r for r in elementary}
    for lid, steps in COMPOSITIONS.items():
        if lid not in lumped or lid in elem:
            continue  # not in this network, or not split in this variant
        oriented = [(elem[s]["subs"], elem[s]["pros"]) if d > 0 else (elem[s]["pros"], elem[s]["subs"])
                    for s, d in steps]
        for k in (1, 2):
            want = atom_map(lumped[lid]["subs"], lumped[lid]["pros"], k)
            got = composed_map(oriented, k)
            if want != got:
                raise ValueError(f"{lid}: composed {'CH'[k - 1]} map differs from the FluxML map")


def species(m, atoms):
    return f"{m}({atoms})" if atoms else m


def relabel(rxn, k):
    """Symbol -> lower-case letter for element column k, in order of first appearance."""
    symbols = dict.fromkeys(a for _, *atoms in rxn["subs"] + rxn["pros"] for a in atoms[k - 1])
    if len(symbols) > 26:
        raise ValueError(f"{rxn['id']}: more than 26 atoms of one element")
    return {a: chr(ord("a") + i) for i, a in enumerate(symbols)}


def write_tsv(reactions, path, k):
    lines = ["#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility"]
    for rxn in reactions:
        letter = relabel(rxn, k)
        subs = "+".join(species(m, "".join(letter[a] for a in atoms[k - 1])) for m, *atoms in rxn["subs"])
        pros = "+".join(species(m, "".join(letter[a] for a in atoms[k - 1])) for m, *atoms in rxn["pros"])
        lines.append(f"{rxn['id']}\t{subs}\t{pros}\t{int(rxn['reversible'])}")
    path.write_text("\n".join(lines) + "\n")


def freeflux_S(path):
    """freeflux's net stoichiometric matrix, the copies of a reaction merged into one column."""
    model = park_model.read_model(path, path.stem)
    S = model.get_net_stoichiometric_matrix()
    S = S.loc[sorted(S.index), list(model.netfluxids)]
    first = {}
    for r in S.columns:
        base = park_model.base_reaction(r)
        if base in first and not S[r].equals(S[first[base]]):
            raise ValueError(f"{path.name}: the copies of {base} differ in stoichiometry")
        first.setdefault(base, r)
    return S.loc[:, list(first.values())].set_axis(list(first), axis=1)


def check_against_matlab(S, mat_path, net):
    m = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)["model"]
    mets = [str(x) for x in m.mets]
    rxns = [str(x) for x in m.rxns]
    keep = [i for i, r in enumerate(rxns) if r not in LEAK_REACTIONS]
    mat_S = np.asarray(m.S, float)[:, keep]
    mat_rxns = [rxns[i] for i in keep]
    if sorted(mets) != list(S.index):
        raise ValueError(f"{net}: balanced metabolites differ: {sorted(set(mets) ^ set(S.index))}")
    if sorted(mat_rxns) != sorted(S.columns):
        raise ValueError(f"{net}: reactions differ: {sorted(set(mat_rxns) ^ set(S.columns))}")
    ours = S.loc[mets, mat_rxns].to_numpy()
    if not np.array_equal(ours, mat_S):
        bad = [(mets[i], mat_rxns[j]) for i, j in zip(*np.nonzero(ours != mat_S))]
        raise ValueError(f"{net}: stoichiometry differs from model.S at {bad}")


def check_net_mapping(S_p, S_v, net, variant):
    """Every steady state of the paper's network (S_p) maps onto one of the variant (S_v)."""
    rng = np.random.default_rng(0)
    K = null_space(S_p.to_numpy())
    for _ in range(5):
        v_p = dict(zip(S_p.columns, K @ rng.normal(size=K.shape[1])))
        v = np.array([sum(c * v_p[l] for l, c in ELEMENTARY_NET[r].items()) if r in ELEMENTARY_NET
                      else v_p[r] for r in S_v.columns])
        if np.max(np.abs(S_v.to_numpy() @ v)) > 1e-10:
            raise ValueError(f"{net}: a steady state of the paper's network does not map onto "
                             f"a {variant} one")


def write_variant(rxns, net, variant, pools, out_dir=None):
    """Write the C and H files of a network; return freeflux's matrix (copies merged).
    out_dir None writes to models/park2019/<net>/."""
    rxns = expand_leaks(expand_equivalents(rxns))
    check_atoms(rxns, pools)
    S = {}
    for k, element in ((1, "C"), (2, "H")):
        path = (park_model.reaction_file(net, variant, element) if out_dir is None
                else Path(out_dir) / f"reactions_{variant}_{element}.tsv")
        write_tsv(rxns, path, k)
        S[element] = freeflux_S(path)
    if not S["C"].equals(S["H"]):
        raise ValueError(f"{net} {variant}: C and H stoichiometry differ")
    return S["C"]


# ------------------------------------------------------------------ main

def main():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    for net, (xml, mat) in NETWORKS.items():
        pools, paper = read_fluxml(xml)
        pools.update(NEW_POOLS)
        check_atoms(paper, pools)
        with tempfile.TemporaryDirectory() as tmp:   # the paper's network, for the checks only
            S_paper = write_variant(paper, net, "paper", pools, out_dir=tmp)
        check_against_matlab(S_paper, mat, net)
        (OUT_DIR / net).mkdir(parents=True, exist_ok=True)
        sizes = []
        for variant, groups in VARIANT_SPLITS.items():
            rxns = split_variant(paper, groups)
            check_atoms(rxns, pools)
            check_compositions(paper, rxns)
            S = write_variant(rxns, net, variant, pools)
            check_net_mapping(S_paper, S, net, variant)
            sizes.append(f"{variant} {len(rxns)}")
        n_rev = sum(r["reversible"] for r in paper)
        equiv = [r["id"] for r in paper if r["equiv"]]
        print(f"{net:10s} paper's network {len(paper)} reactions ({n_rev} reversible), "
              f"S matches {mat.name}; {', '.join(sizes)}; "
              f"equivalent pyruvate H in {', '.join(equiv) or 'none'}; "
              f"solvent leaks in {', '.join(r['id'] for r in paper if r['leak']) or 'none'}")


if __name__ == "__main__":
    main()
