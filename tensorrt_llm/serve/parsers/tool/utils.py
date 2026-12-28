# Adapted from https://github.com/sgl-project/sglang/blob/083629c23564e1a64deaa052f1df5c5d914358d8/python/sglang/srt/function_call/qwen25_detector.py
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import re
from collections import deque
from json import JSONDecodeError, JSONDecoder
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple
from urllib.parse import unquote

import partial_json_parser
from partial_json_parser.core.options import Allow


def find_common_prefix(s1: str, s2: str) -> str:
    prefix = ""
    min_length = min(len(s1), len(s2))
    for i in range(0, min_length):
        if s1[i] == s2[i]:
            prefix += s1[i]
        else:
            break
    return prefix


_STRICT_JSON_DECODER = JSONDecoder()
_NON_STRICT_JSON_DECODER = JSONDecoder(strict=False)


def partial_json_loads(input_str: str,
                       flags: Allow,
                       *,
                       strict: bool = True) -> tuple[Any, int]:
    """Parse incomplete or partial JSON strings commonly encountered during streaming.

    Args:
        input_str (str): The potentially incomplete JSON string to parse.
        flags (Allow): Bitwise flags controlling what types of partial data are allowed.
            Common flags include:
            - Allow.STR: Allow partial strings (e.g., '"hello wo' -> 'hello wo')
            - Allow.OBJ: Allow partial objects (e.g., '{"key":' -> {'key': None})
            - Allow.ARR: Allow partial arrays (e.g., '[1, 2,' -> [1, 2])
            - Allow.ALL: Allow all types of partial data
        strict (bool): When False, allow unescaped control characters inside JSON strings.

    Returns:
        Tuple[Any, int]: A tuple containing:
            - parsed_object: The Python object parsed from the JSON
            - consumed_length: Number of characters consumed from input_str
    """
    try:
        if strict:
            return (partial_json_parser.loads(input_str, flags), len(input_str))
        return (
            partial_json_parser.loads(input_str,
                                      flags,
                                      parser=_NON_STRICT_JSON_DECODER.decode),
            len(input_str),
        )
    except (JSONDecodeError, IndexError) as e:
        msg = getattr(e, "msg", str(e))
        if "Extra data" in msg or "pop from empty list" in msg:
            start = len(input_str) - len(input_str.lstrip())
            decoder = _STRICT_JSON_DECODER if strict else _NON_STRICT_JSON_DECODER
            obj, end = decoder.raw_decode(input_str, start)
            return obj, end
        raise


def is_complete_json(input_str: str) -> bool:
    try:
        json.loads(input_str)
        return True
    except JSONDecodeError:
        return False


# A JSON pointer token that indexes an array (RFC 6901, section 4).
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


def _resolve_local_ref(ref: Any, root: Any) -> Any:
    """The subschema of `root` named by a local reference like ``#/$defs/X``.

    The fragment is percent-decoded into a JSON pointer before its tokens are
    split and unescaped (RFC 6901, section 6), so ``#/$defs/My%20Model`` names
    the definition ``My Model``.

    None for a reference into another document, a named anchor, a fragment
    that is not valid percent-encoded UTF-8, or a pointer that names nothing
    in `root`.
    """
    if not isinstance(ref, str) or not isinstance(root, dict):
        return None
    if not ref.startswith("#"):
        return None
    try:
        pointer = unquote(ref[1:], errors="strict")
    except UnicodeDecodeError:
        return None
    if pointer and not pointer.startswith("/"):
        return None
    node = root
    for token in pointer.split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            if token not in node:
                return None
            node = node[token]
        elif isinstance(node, list):
            # An array index is "0" or ASCII digits without a leading zero
            # (RFC 6901, section 4); "-", other digit characters such as "²",
            # indices wider than len(node) (which would also exceed Python's
            # int-from-str digit cap), and out-of-range indices name nothing.
            if not _ARRAY_INDEX.fullmatch(token):
                return None
            if len(token) > len(str(len(node))):
                return None
            index = int(token)
            if index >= len(node):
                return None
            node = node[index]
        else:
            return None
    return node


def _infer_enum_type(enum_values: List[Any]) -> str:
    if not enum_values:
        return "string"
    enum_types: Set[str] = set()
    for value in enum_values:
        if value is None:
            enum_types.add("null")
        elif isinstance(value, bool):
            enum_types.add("boolean")
        elif isinstance(value, int):
            enum_types.add("integer")
        elif isinstance(value, float):
            enum_types.add("number")
        elif isinstance(value, str):
            enum_types.add("string")
        elif isinstance(value, list):
            enum_types.add("array")
        elif isinstance(value, dict):
            enum_types.add("object")
    if len(enum_types) == 1:
        return enum_types.pop()
    return "string"


_REF_TYPE_SIBLING_KEYS = frozenset({
    "type",
    "enum",
    "properties",
    "items",
    "anyOf",
    "oneOf",
    "allOf",
})


def _unwrap_pure_ref(
    schema: Dict[str, Any],
    root: Optional[Dict[str, Any]],
    sibling_keys: frozenset[str],
    cache: Optional[Dict[Tuple[int, int], Any]] = None,
    check_entry_cache: bool = False,
) -> Tuple[Dict[str, Any], List[int], bool]:
    """Follow local ``$ref`` wrappers that carry no semantic sibling keywords.

    Stops early when ``cache`` already contains an entry for the current node
    (including negative entry-only keys when ``check_entry_cache`` is ``True``).
    Returns ``(target, traversed_ids, hit_cycle)``.
    """
    cur = schema
    seen: Set[int] = set()
    path: List[int] = []
    root_id = id(root)
    hit_cycle = False
    while isinstance(cur, dict):
        cid = id(cur)
        if cache is not None and ((cid, root_id) in cache or
                                  (check_entry_cache and
                                   (-cid, root_id) in cache)):
            break
        if cid in seen:
            hit_cycle = True
            break
        if not isinstance(cur.get("$ref"),
                          str) or sibling_keys.intersection(cur):
            break
        seen.add(cid)
        path.append(cid)
        resolved = _resolve_local_ref(cur["$ref"], root)
        if not isinstance(resolved, dict):
            break
        cur = resolved
    return cur, path, hit_cycle


def _tools_schema_key(tools: Any) -> Tuple[Any, ...]:
    """Return a cache-invalidation key for a sequence of tool definitions.

    Keying on each parameter dict's top-level value identities (rather than
    ``id(tools)`` or ``id(tool.function.parameters)``) keeps caches warm when
    callers rebuild ``FunctionDefinition`` wrappers around the same underlying
    schema sub-dicts (e.g., Pydantic shallow-copying ``parameters`` per chunk).
    """
    if not tools:
        return ()
    items: List[Tuple[Any, Any]] = []
    for tool in tools:
        fn = getattr(tool, "function", None)
        if fn is None:
            continue
        params = getattr(fn, "parameters", None)
        if isinstance(params, dict) and params.get("properties"):
            items.append(
                (fn.name, tuple(sorted((k, id(v)) for k, v in params.items()))))
        else:
            items.append((fn.name, None))
    return tuple(items)


def _direct_schema_type(node: Dict[str, Any]) -> Optional[str]:
    if "type" in node:
        type_value = node["type"]
        if isinstance(type_value, str):
            return type_value or None
        if isinstance(type_value, list) and type_value:
            str_types = [t for t in type_value if isinstance(t, str) and t]
            if str_types:
                non_null = [t for t in str_types if t != "null"]
                return non_null[0] if non_null else "string"
    return None


# Optional per-run operation counters populated only when tests set this dict.
_SOLVER_STATS: Optional[Dict[str, int]] = None


def _solve_scc(
    comp: List[Dict[str, Any]],
    comp_ids: Set[int],
    resolved_refs: Dict[int, Any],
    cache: Dict[Tuple[int, int], Optional[str]],
    root_id: int,
) -> None:
    """Solve all nodes in a cyclic SCC to an exact, order-independent fixed point.

    Every child outside ``comp_ids`` is already evaluated and stored in
    ``cache`` (Tarjan emits SCCs in reverse topological order). Solves in four
    steps so every node satisfies its exact local inference equation (matching
    an equivalent external wrapper copy):

    1. Stratified ``non-None`` reachability with clause-tier fallthrough
       (``type`` > ``$ref`` > ``anyOf``/``oneOf`` > ``enum``/``allOf``/``properties``/``items``)
       so cyclic ``$ref`` or ``anyOf``/``oneOf`` cycles without an independent
       ``non-None`` exit fall through to their sibling clauses in priority order.
    2. Assign each ``non-None`` node its unique active rule
       (``FIXED``, ``REF``, ``ANY``, or ``ALL``) with self-loops removed.
    3. Partition ``non-None`` nodes into ``"string"`` vs grounded non-string
       via exact Tarjan SCC decomposition and iterative reverse-BFS grounding.
    4. Resolve exact non-string types on the out-degree-<=1 primary functional
       graph, breaking pure cycles canonically via synchronous BFS ``seed_type``.
    """
    id_to_node: Dict[int, Dict[str, Any]] = {id(n): n for n in comp}
    comp_order: List[int] = [id(n) for n in comp]
    stats = _SOLVER_STATS

    def _tarjan_sccs(
        nodes: List[int],
        get_children: Callable[[int], List[int]],
        count_key: Optional[str] = None,
    ) -> List[List[int]]:
        node_set = set(nodes)
        idx_map: Dict[int, int] = {}
        low_map: Dict[int, int] = {}
        on_stk: Set[int] = set()
        stk: List[int] = []
        out_sccs: List[List[int]] = []
        cur_i = 0
        for root_u in nodes:
            if root_u in idx_map:
                continue
            if stats is not None and count_key is not None:
                stats[count_key] = stats.get(count_key, 0) + 1
            idx_map[root_u] = cur_i
            low_map[root_u] = cur_i
            cur_i += 1
            on_stk.add(root_u)
            stk.append(root_u)
            t_dfs: List[List[Any]] = [[root_u, get_children(root_u), 0]]
            while t_dfs:
                tfr = t_dfs[-1]
                tu = tfr[0]
                t_ch = tfr[1]
                ti = tfr[2]
                if ti < len(t_ch):
                    tfr[2] = ti + 1
                    tc = t_ch[ti]
                    if stats is not None and count_key is not None:
                        stats[count_key] = stats.get(count_key, 0) + 1
                    if tc not in node_set:
                        continue
                    if tc not in idx_map:
                        idx_map[tc] = cur_i
                        low_map[tc] = cur_i
                        cur_i += 1
                        on_stk.add(tc)
                        stk.append(tc)
                        t_dfs.append([tc, get_children(tc), 0])
                    elif tc in on_stk and idx_map[tc] < low_map[tu]:
                        low_map[tu] = idx_map[tc]
                else:
                    t_dfs.pop()
                    if t_dfs:
                        tpu = t_dfs[-1][0]
                        if low_map[tu] < low_map[tpu]:
                            low_map[tpu] = low_map[tu]
                    if low_map[tu] == idx_map[tu]:
                        sub_c: List[int] = []
                        while True:
                            tw = stk.pop()
                            on_stk.discard(tw)
                            sub_c.append(tw)
                            if tw == tu:
                                break
                        out_sccs.append(sub_c)
        return out_sccs

    # Step 1: O(|V|+|E|) stratified non-None reachability with clause-tier
    # fallthrough (tier_kind: 0=TYPE, 1=REF, 2=ANY, 3=BASE).
    tiers: Dict[int, List[Tuple[int, bool, List[int]]]] = {}
    tier_idx: Dict[int, int] = {}
    active_tier: Dict[int, int] = {}
    non_none: Set[int] = set()
    resolved_nn: Set[int] = set()

    for node in comp:
        nid = id(node)
        if _direct_schema_type(node) is not None:
            non_none.add(nid)
            resolved_nn.add(nid)
            active_tier[nid] = 0
            continue

        cand: List[Tuple[int, bool, List[int]]] = []
        if "$ref" in node:
            target = resolved_refs.get(nid)
            if isinstance(target, dict):
                tid = id(target)
                if tid in comp_ids:
                    cand.append((1, False, [tid]))
                elif cache.get((tid, root_id)):
                    cand.append((1, True, []))

        if "anyOf" in node or "oneOf" in node:
            sub = node.get("anyOf") or node.get("oneOf")
            if isinstance(sub, list):
                any_in: List[int] = []
                seen_a: Set[int] = set()
                any_ext_nn = False
                for s in sub:
                    if not isinstance(s, dict):
                        continue
                    sid = id(s)
                    if sid in comp_ids:
                        if sid not in seen_a:
                            seen_a.add(sid)
                            any_in.append(sid)
                    elif cache.get((sid, root_id)):
                        any_ext_nn = True
                if any_ext_nn or any_in:
                    cand.append((2, any_ext_nn, any_in))

        has_base = False
        if "enum" in node and isinstance(node["enum"], list):
            if _infer_enum_type(node["enum"]) is not None:
                has_base = True
        elif "allOf" in node and isinstance(node["allOf"], list):
            has_base = True
        elif "properties" in node or "items" in node:
            has_base = True
        if has_base:
            cand.append((3, True, []))

        if not cand:
            continue
        if cand[0][1]:
            non_none.add(nid)
            resolved_nn.add(nid)
            active_tier[nid] = cand[0][0]
        else:
            tiers[nid] = cand

    # Step 1a: Exact non_none set via one O(|V|+|E|) reverse BFS across all
    # candidate tier edges (every tier edge is existential for non-None).
    rev_all: Dict[int, List[int]] = {}
    nn_q: List[int] = []
    for nid in comp_order:
        if nid in non_none:
            nn_q.append(nid)
            continue
        t_u = tiers.get(nid)
        if not t_u:
            continue
        has_imm = False
        for _, imm, edges in t_u:
            if imm:
                has_imm = True
            for c in edges:
                if c != nid:
                    rev_all.setdefault(c, []).append(nid)
                    if stats is not None:
                        stats["nn_edge_visits"] = (
                            stats.get("nn_edge_visits", 0) + 1)
        if has_imm:
            non_none.add(nid)
            nn_q.append(nid)

    qi = 0
    while qi < len(nn_q):
        c = nn_q[qi]
        qi += 1
        rlist = rev_all.get(c)
        if rlist:
            if stats is not None:
                stats["nn_edge_visits"] = (stats.get("nn_edge_visits", 0) +
                                           len(rlist))
            for pid in rlist:
                if pid not in non_none:
                    non_none.add(pid)
                    nn_q.append(pid)

    for node in comp:
        nid = id(node)
        if nid not in non_none:
            cache[(nid, root_id)] = None

    if not non_none:
        return

    non_none_list: List[int] = [nid for nid in comp_order if nid in non_none]

    # Filter each non-None node's tiers to live non-self edges (dropping pure
    # self-loop / dead tiers that must fall through).
    undecided: Dict[int, None] = {}
    for nid in non_none_list:
        if nid in resolved_nn:
            continue
        filtered: List[Tuple[int, bool, List[int]]] = []
        for tk, imm, edges in tiers[nid]:
            if imm:
                filtered.append((tk, True, []))
            else:
                live_e = [c for c in edges if c in non_none and c != nid]
                if live_e:
                    filtered.append((tk, False, live_e))
        tiers[nid] = filtered
        if filtered[0][1]:
            resolved_nn.add(nid)
            tier_idx[nid] = 0
            active_tier[nid] = filtered[0][0]
            if stats is not None:
                stats["nn_commits"] = stats.get("nn_commits", 0) + 1
        else:
            tier_idx[nid] = 0
            undecided[nid] = None

    # Step 1b: Order-independent O((|V|+|E|) log |V|) simultaneous sink-SCC
    # wave resolution using persistent per-tier reverse adjacency, Union-Find
    # cycle contraction, and an out-watch Link-Cut Tree forest.
    if undecided:
        max_tiers = max(len(tiers[u]) for u in undecided)
        rev_by_tier: List[Dict[int, List[int]]] = [{} for _ in range(max_tiers)]
        ready: List[List[int]] = [[] for _ in range(max_tiers)]
        newly_dead_nn: List[int] = []

        def _register_tier(u: int, j: int) -> None:
            edges = tiers[u][j][2]
            hit = False
            for c in edges:
                if stats is not None:
                    stats["nn_edge_visits"] = (stats.get("nn_edge_visits", 0) +
                                               1)
                if c in resolved_nn:
                    hit = True
                    break
            if hit:
                ready[j].append(u)
                return
            for c in edges:
                if c in undecided:
                    rev_by_tier[j].setdefault(c, []).append(u)

        def _commit_nn(u: int, j: int) -> None:
            resolved_nn.add(u)
            tier_idx[u] = j
            active_tier[u] = tiers[u][j][0]
            undecided.pop(u, None)
            newly_dead_nn.append(u)
            if stats is not None:
                stats["nn_commits"] = stats.get("nn_commits", 0) + 1
            for pj in range(max_tiers):
                rev_list = rev_by_tier[pj].pop(u, None)
                if rev_list:
                    if stats is not None:
                        stats["nn_edge_visits"] = (
                            stats.get("nn_edge_visits", 0) + len(rev_list))
                    for pid in rev_list:
                        if pid in undecided:
                            ready[pj].append(pid)

        def _drain_nn() -> None:
            while undecided:
                progressed = False
                for j in range(max_tiers):
                    if not ready[j]:
                        continue
                    if j == 0:
                        q0 = ready[0]
                        qi_0 = 0
                        while qi_0 < len(q0):
                            u = q0[qi_0]
                            qi_0 += 1
                            if u in undecided:
                                _commit_nn(u, 0)
                                progressed = True
                        q0.clear()
                        if progressed:
                            break
                    else:
                        wave = [u for u in ready[j] if u in undecided]
                        ready[j].clear()
                        if wave:
                            seen_w: Set[int] = set()
                            for u in wave:
                                if u not in seen_w and u in undecided:
                                    seen_w.add(u)
                                    _commit_nn(u, j)
                            progressed = True
                            break
                if not progressed:
                    break

        for u in list(undecided):
            _register_tier(u, 0)
        _drain_nn()
        newly_dead_nn.clear()

        if undecided:
            u_list = list(undecided)
            m_u = len(u_list)
            orig_of = [0] + u_list
            u_of: Dict[int, int] = {
                nid: idx
                for idx, nid in enumerate(u_list, 1)
            }
            dsu_p = list(range(m_u + 1))
            node_edges: List[
                List[int]] = [[]] + [list(tiers[nid][0][2]) for nid in u_list]
            node_eptr = [0] * (m_u + 1)
            comp_members: List[List[int]] = [[]] + [[i]
                                                    for i in range(1, m_u + 1)]
            comp_unsc: List[List[int]] = [[]] + [[i] for i in range(1, m_u + 1)]
            comp_adv: List[List[int]] = [[]] + [[i] if len(
                tiers[orig_of[i]]) > 1 else [] for i in range(1, m_u + 1)]

            def _dsu_find(x: int) -> int:
                r = x
                while dsu_p[r] != r:
                    r = dsu_p[r]
                while dsu_p[x] != r:
                    nx = dsu_p[x]
                    dsu_p[x] = r
                    x = nx
                return r

            def _dsu_union(a: int, b: int) -> int:
                ra = _dsu_find(a)
                rb = _dsu_find(b)
                if ra == rb:
                    return ra
                if len(comp_members[ra]) < len(comp_members[rb]):
                    ra, rb = rb, ra
                dsu_p[rb] = ra
                comp_members[ra].extend(comp_members[rb])
                comp_members[rb].clear()
                if comp_unsc[rb]:
                    comp_unsc[ra].extend(comp_unsc[rb])
                    comp_unsc[rb].clear()
                if comp_adv[rb]:
                    comp_adv[ra].extend(comp_adv[rb])
                    comp_adv[rb].clear()
                return ra

            # Standard splay Link-Cut Tree maintaining the directed out-watch
            # forest over undecided super-nodes for O(log n) cycle detection.
            ow_ch0 = [0] * (m_u + 1)
            ow_ch1 = [0] * (m_u + 1)
            ow_fa = [0] * (m_u + 1)
            ow_par = [0] * (m_u + 1)
            ow_children: List[Dict[int, None]] = [{} for _ in range(m_u + 1)]

            def _ow_is_root(x: int) -> bool:
                p = ow_fa[x]
                return p == 0 or (ow_ch0[p] != x and ow_ch1[p] != x)

            def _ow_rot(x: int) -> None:
                y = ow_fa[x]
                z = ow_fa[y]
                y_is_r = z == 0 or (ow_ch0[z] != y and ow_ch1[z] != y)
                if ow_ch0[y] == x:
                    b = ow_ch1[x]
                    ow_ch1[x] = y
                    ow_ch0[y] = b
                else:
                    b = ow_ch0[x]
                    ow_ch0[x] = y
                    ow_ch1[y] = b
                if b:
                    ow_fa[b] = y
                ow_fa[y] = x
                ow_fa[x] = z
                if not y_is_r:
                    if ow_ch0[z] == y:
                        ow_ch0[z] = x
                    else:
                        ow_ch1[z] = x

            def _ow_splay(x: int) -> None:
                while not _ow_is_root(x):
                    y = ow_fa[x]
                    if not _ow_is_root(y):
                        z = ow_fa[y]
                        if (ow_ch0[z] == y) == (ow_ch0[y] == x):
                            _ow_rot(y)
                        else:
                            _ow_rot(x)
                    _ow_rot(x)

            def _ow_access(x: int) -> None:
                last = 0
                cur = x
                while cur:
                    _ow_splay(cur)
                    ow_ch1[cur] = last
                    last = cur
                    cur = ow_fa[cur]
                _ow_splay(x)

            def _ow_find_root(x: int) -> int:
                _ow_access(x)
                while ow_ch0[x]:
                    x = ow_ch0[x]
                _ow_splay(x)
                return x

            def _ow_detach(x: int) -> None:
                p = ow_par[x]
                if p:
                    _ow_access(x)
                    lc = ow_ch0[x]
                    if lc:
                        ow_fa[lc] = 0
                        ow_ch0[x] = 0
                    ow_children[p].pop(x, None)
                    ow_par[x] = 0

            def _ow_attach(x: int, p: int) -> None:
                if ow_par[x]:
                    _ow_detach(x)
                _ow_access(x)
                _ow_access(p)
                ow_fa[x] = p
                ow_par[x] = p
                ow_children[p][x] = None

            need_scan: List[int] = list(range(1, m_u + 1))
            while undecided and need_scan:
                visited_wave: Set[int] = set()
                wave_sinks: List[int] = []
                for sr0 in need_scan:
                    sr = _dsu_find(sr0)
                    if (orig_of[sr] not in undecided or sr in visited_wave
                            or ow_par[sr] != 0):
                        continue
                    stk_rep: List[int] = [sr]
                    in_stk: Set[int] = {sr}
                    pending_watch: Dict[int, int] = {}
                    while stk_rep:
                        cur = _dsu_find(stk_rep[-1])
                        stk_rep[-1] = cur
                        unsc = comp_unsc[cur]
                        found_rc = 0
                        while unsc:
                            ui = unsc[-1]
                            if orig_of[ui] not in undecided:
                                unsc.pop()
                                continue
                            edges_u = node_edges[ui]
                            ep = node_eptr[ui]
                            n_edges_u = len(edges_u)
                            while ep < n_edges_u:
                                c = edges_u[ep]
                                ep += 1
                                if stats is not None:
                                    stats["nn_tarjan_visits"] = (
                                        stats.get("nn_tarjan_visits", 0) + 1)
                                if c not in undecided:
                                    continue
                                ci = u_of[c]
                                rc = _dsu_find(ci)
                                if rc != cur:
                                    found_rc = rc
                                    break
                            node_eptr[ui] = ep
                            if ep >= n_edges_u:
                                unsc.pop()
                            if found_rc:
                                break
                        if not found_rc:
                            wave_sinks.append(cur)
                            visited_wave.add(cur)
                            stk_rep.pop()
                            in_stk.discard(cur)
                            while stk_rep:
                                parent_rep = _dsu_find(stk_rep.pop())
                                in_stk.discard(parent_rep)
                                t_parent = _dsu_find(
                                    pending_watch.pop(parent_rep))
                                _ow_attach(parent_rep, t_parent)
                                visited_wave.add(parent_rep)
                            break
                        root_c = _dsu_find(_ow_find_root(found_rc))
                        if root_c in in_stk:
                            cyc_set: Set[int] = set()
                            p = found_rc
                            while p != root_c and p != 0:
                                cyc_set.add(p)
                                p = _dsu_find(ow_par[p]) if ow_par[p] else 0
                            prev_top = 0
                            while True:
                                top = _dsu_find(stk_rep.pop())
                                in_stk.discard(top)
                                cyc_set.add(top)
                                if prev_top and top in pending_watch:
                                    pw = _dsu_find(pending_watch.pop(top))
                                    while pw != prev_top and pw != 0:
                                        cyc_set.add(pw)
                                        pw = (_dsu_find(ow_par[pw])
                                              if ow_par[pw] else 0)
                                else:
                                    pending_watch.pop(top, None)
                                prev_top = top
                                if top == root_c:
                                    break
                            for x in cyc_set:
                                _ow_detach(x)
                            it_c = iter(cyc_set)
                            merged = next(it_c)
                            for x in it_c:
                                merged = _dsu_union(merged, x)
                            for x in cyc_set:
                                if x != merged:
                                    _ow_attach(x, merged)
                            stk_rep.append(merged)
                            in_stk.add(merged)
                        elif root_c in visited_wave:
                            _ow_attach(cur, found_rc)
                            visited_wave.add(cur)
                            stk_rep.pop()
                            in_stk.discard(cur)
                            while stk_rep:
                                parent_rep = _dsu_find(stk_rep.pop())
                                in_stk.discard(parent_rep)
                                t_parent = _dsu_find(
                                    pending_watch.pop(parent_rep))
                                _ow_attach(parent_rep, t_parent)
                                visited_wave.add(parent_rep)
                            break
                        else:
                            pending_watch[cur] = found_rc
                            stk_rep.append(root_c)
                            in_stk.add(root_c)

                if not wave_sinks:
                    break

                # Advance ALL sink SCCs of this wave simultaneously so sibling
                # sink SCCs never race in DFS order.
                wave_commits: List[Tuple[int, int]] = []
                next_need_scan: List[int] = []
                seen_next: Set[int] = set()
                for s in wave_sinks:
                    adv_list = comp_adv[s]
                    if not adv_list:
                        # Permanently None sink SCC: no remaining tiers.
                        for mi in comp_members[s]:
                            u_nid = orig_of[mi]
                            if u_nid in undecided:
                                undecided.pop(u_nid, None)
                                newly_dead_nn.append(u_nid)
                        continue
                    next_adv: List[int] = []
                    for ui in adv_list:
                        u_nid = orig_of[ui]
                        if u_nid not in undecided:
                            continue
                        new_j = tier_idx[u_nid] + 1
                        tier_idx[u_nid] = new_j
                        _, imm_u, edges_new = tiers[u_nid][new_j]
                        if imm_u:
                            wave_commits.append((u_nid, new_j))
                        else:
                            _register_tier(u_nid, new_j)
                            if edges_new:
                                node_edges[ui].extend(edges_new)
                                comp_unsc[s].append(ui)
                            if new_j + 1 < len(tiers[u_nid]):
                                next_adv.append(ui)
                    comp_adv[s] = next_adv
                    if s not in seen_next:
                        seen_next.add(s)
                        next_need_scan.append(s)

                for u_nid, new_j in wave_commits:
                    if u_nid in undecided:
                        _commit_nn(u_nid, new_j)
                if wave_commits or any(ready):
                    _drain_nn()

                if newly_dead_nn:
                    for u_nid in newly_dead_nn:
                        di = u_of.get(u_nid)
                        if di is None:
                            continue
                        _ow_detach(di)
                        for ch in list(ow_children[di]):
                            _ow_detach(ch)
                            if orig_of[ch] in undecided:
                                rch = _dsu_find(ch)
                                if ow_par[rch] == 0 and rch not in seen_next:
                                    seen_next.add(rch)
                                    next_need_scan.append(rch)
                    newly_dead_nn.clear()

                need_scan = [
                    r for r in next_need_scan
                    if orig_of[_dsu_find(r)] in undecided
                ]

    # Step 1c: Post-convergence priority upgrade (at most 2 Tarjan passes for
    # tier caps 1 and 0, strictly O(|V|+|E|)). If a node advanced to a lower
    # fallback tier while its higher-priority $ref / anyOf target was still
    # unresolved, and that target resolved outside a pure higher-tier cycle,
    # upgrade the node strictly back to its highest live tier so lower
    # fallbacks cannot leak "string" into a satisfied higher tier.
    for cap in (1, 0):
        has_candidate = any(nid in tiers and tier_idx[nid] > cap
                            for nid in non_none_list)
        if not has_candidate:
            continue
        prop_j: Dict[int, int] = {}
        prop_imm: Dict[int, bool] = {}
        prop_edges: Dict[int, List[int]] = {}
        for nid in non_none_list:
            if nid not in tiers:
                prop_j[nid] = 0
                prop_imm[nid] = True
                prop_edges[nid] = []
            else:
                j_use = cap if tier_idx[nid] > cap else tier_idx[nid]
                prop_j[nid] = j_use
                _, imm_c, edges_c = tiers[nid][j_use]
                prop_imm[nid] = imm_c
                prop_edges[nid] = [] if imm_c else edges_c

        ml_grounded: Set[int] = set()
        for sub in _tarjan_sccs(non_none_list, lambda u: prop_edges[u],
                                "nn_tarjan_visits"):
            sub_set = set(sub)
            reaches_grounded = any(prop_imm[u] or any(c in ml_grounded
                                                      for c in prop_edges[u])
                                   for u in sub_set)
            if reaches_grounded:
                for u in sub_set:
                    if u in tiers and prop_j[u] < tier_idx[u]:
                        tier_idx[u] = prop_j[u]
                        active_tier[u] = tiers[u][prop_j[u]][0]
            ml_grounded.update(sub_set)

    # Step 2: Unique active rule per non-None node (with self-loops stripped).
    # When a node in a cyclic sink advanced past a higher $ref / anyOf tier
    # whose targets subsequently became non-None, keep those higher-tier
    # targets ahead of the fallback tier so every node satisfies its exact
    # local inference equation (matching an equivalent external wrapper copy).
    # rule_kind: 0=FIXED, 1=REF, 2=ANY, 3=ALL
    all_nodes: List[int] = list(non_none_list)
    rule_kind: Dict[int, int] = {}
    fixed_val: Dict[int, str] = {}
    ordered_children: Dict[int, List[Tuple[bool, Any]]] = {}
    in_children: Dict[int, List[int]] = {}
    rev_edges: Dict[int, List[int]] = {nid: [] for nid in non_none_list}
    ext_non_str: Dict[int, Optional[str]] = {}
    all_live_count: Dict[int, int] = {}
    is_string: Set[int] = set()
    str_q: List[int] = []

    for nid in non_none_list:
        node = id_to_node[nid]
        tk = active_tier[nid]
        # Collect any non-self targets from skipped higher tiers that ended up
        # non-None after the sink cycle resolved.
        skipped_in: List[int] = []
        seen_skip: Set[int] = set()
        if nid in tiers and tier_idx[nid] > 0:
            for prev_i in range(tier_idx[nid]):
                for cid in tiers[nid][prev_i][2]:
                    if cid in non_none and cid != nid and cid not in seen_skip:
                        seen_skip.add(cid)
                        skipped_in.append(cid)

        if tk == 0:
            direct_t = _direct_schema_type(node)
            assert direct_t is not None
            rule_kind[nid] = 0
            fixed_val[nid] = direct_t
            in_children[nid] = []
            if direct_t == "string":
                is_string.add(nid)
                str_q.append(nid)
            continue

        if tk == 1:
            target = resolved_refs.get(nid)
            assert isinstance(target, dict)
            tid = id(target)
            if tid in non_none:
                rule_kind[nid] = 1
                ordered_children[nid] = [(False, tid)]
                in_children[nid] = [tid] if tid != nid else []
                if tid != nid:
                    rev_edges[tid].append(nid)
            else:
                tv = cache.get((tid, root_id))
                assert tv
                rule_kind[nid] = 0
                fixed_val[nid] = tv
                in_children[nid] = []
                if tv == "string":
                    is_string.add(nid)
                    str_q.append(nid)
            continue

        if tk == 2:
            sub = node.get("anyOf") or node.get("oneOf")
            assert isinstance(sub, list)
            ord_ch: List[Tuple[bool, Any]] = [(False, c) for c in skipped_in]
            in_ch: List[int] = list(skipped_in)
            seen_in: Set[int] = set(skipped_in)
            has_ext_str = False
            first_ext_ns: Optional[str] = None
            for s in sub:
                if not isinstance(s, dict):
                    continue
                sid = id(s)
                if sid in non_none:
                    if sid != nid:
                        ord_ch.append((False, sid))
                        if sid not in seen_in:
                            seen_in.add(sid)
                            in_ch.append(sid)
                elif sid not in comp_ids:
                    sv = cache.get((sid, root_id))
                    if sv:
                        ord_ch.append((True, sv))
                        if sv == "string":
                            has_ext_str = True
                        elif first_ext_ns is None:
                            first_ext_ns = sv
            rule_kind[nid] = 2
            ordered_children[nid] = ord_ch
            in_children[nid] = in_ch
            ext_non_str[nid] = first_ext_ns
            for sid in in_ch:
                rev_edges[sid].append(nid)
            if has_ext_str or (first_ext_ns is None and not in_ch):
                is_string.add(nid)
                str_q.append(nid)
            continue

        # tk == 3: terminal fallback (enum > allOf > properties > items)
        base_fixed: Optional[str] = None
        is_base_allof = False
        if "enum" in node and isinstance(node["enum"], list):
            base_fixed = _infer_enum_type(node["enum"])
        elif "allOf" in node and isinstance(node["allOf"], list):
            is_base_allof = True
        else:
            base_fixed = "object" if "properties" in node else "array"

        if not is_base_allof:
            assert base_fixed is not None
            if not skipped_in:
                rule_kind[nid] = 0
                fixed_val[nid] = base_fixed
                in_children[nid] = []
                if base_fixed == "string":
                    is_string.add(nid)
                    str_q.append(nid)
            else:
                rule_kind[nid] = 2
                ordered_children[nid] = [(False, c) for c in skipped_in
                                         ] + [(True, base_fixed)]
                in_children[nid] = skipped_in
                ext_non_str[
                    nid] = None if base_fixed == "string" else base_fixed
                for sid in skipped_in:
                    rev_edges[sid].append(nid)
                if base_fixed == "string":
                    is_string.add(nid)
                    str_q.append(nid)
            continue

        ord_ch = []
        in_ch = []
        seen_in = set()
        first_ext_ns = None
        for s in node["allOf"]:
            if not isinstance(s, dict):
                continue
            sid = id(s)
            if sid in non_none:
                if sid != nid:
                    ord_ch.append((False, sid))
                    if sid not in seen_in:
                        seen_in.add(sid)
                        in_ch.append(sid)
            elif sid not in comp_ids:
                sv = cache.get((sid, root_id))
                if sv and sv != "string":
                    ord_ch.append((True, sv))
                    if first_ext_ns is None:
                        first_ext_ns = sv
        if not skipped_in:
            rule_kind[nid] = 3
            ordered_children[nid] = ord_ch
            in_children[nid] = in_ch
            ext_non_str[nid] = first_ext_ns
            all_live_count[nid] = len(in_ch)
            for sid in in_ch:
                rev_edges[sid].append(nid)
            if first_ext_ns is None and not in_ch:
                is_string.add(nid)
                str_q.append(nid)
        else:
            # Keep higher-tier ANY/REF constraints ahead of the fallback allOf
            # via a synthetic internal allOf node (`-nid`).
            fb_id = -nid
            all_nodes.append(fb_id)
            rev_edges[fb_id] = [nid]
            rule_kind[fb_id] = 3
            ordered_children[fb_id] = ord_ch
            in_children[fb_id] = in_ch
            ext_non_str[fb_id] = first_ext_ns
            all_live_count[fb_id] = len(in_ch)
            for sid in in_ch:
                rev_edges[sid].append(fb_id)
            if first_ext_ns is None and not in_ch:
                is_string.add(fb_id)
                str_q.append(fb_id)

            rule_kind[nid] = 2
            ordered_children[nid] = [(False, c)
                                     for c in skipped_in] + [(False, fb_id)]
            in_children[nid] = skipped_in + [fb_id]
            ext_non_str[nid] = None
            for sid in skipped_in:
                rev_edges[sid].append(nid)

    # Step 3: Exact partition into "string" vs grounded non-string.
    # First short-circuit pure REF chains (`rule_kind == 1`) so self-loops like
    # `allOf([{"$ref": "#/$defs/u"}, ...])` collapse before fixed-point search.
    ref_rep: Dict[int, int] = {}
    for u in all_nodes:
        if u in ref_rep:
            continue
        if rule_kind[u] != 1:
            ref_rep[u] = u
            continue
        cur = u
        r_chain: List[int] = []
        r_seen: Set[int] = set()
        while cur not in ref_rep and rule_kind[cur] == 1:
            if cur in r_seen or not in_children[cur]:
                for x in r_chain:
                    ref_rep[x] = 0
                cur = 0
                break
            r_seen.add(cur)
            r_chain.append(cur)
            cur = in_children[cur][0]
        if cur != 0:
            tgt = ref_rep.get(cur, cur)
            for x in r_chain:
                ref_rep[x] = tgt
            ref_rep.setdefault(cur, tgt)

    core_nodes: List[int] = [u for u in all_nodes if rule_kind[u] != 1]
    core_in: Dict[int, List[int]] = {}
    core_rev: Dict[int, List[int]] = {u: [] for u in core_nodes}
    core_all_cnt: Dict[int, int] = {}
    core_str: Set[int] = {u for u in core_nodes if u in is_string}
    core_str_q: List[int] = [u for u in core_nodes if u in core_str]

    for u in core_nodes:
        seen_c: Set[int] = set()
        c_list: List[int] = []
        has_dead_ref_cyc = False
        for c in in_children[u]:
            rc = ref_rep[c]
            if rc == 0:
                has_dead_ref_cyc = True
                continue
            if rc != u and rc not in seen_c:
                seen_c.add(rc)
                c_list.append(rc)
                core_rev[rc].append(u)
        core_in[u] = c_list
        rk = rule_kind[u]
        if rk == 2 and has_dead_ref_cyc and u not in core_str:
            core_str.add(u)
            core_str_q.append(u)
        elif rk == 3:
            core_all_cnt[u] = len(c_list)
            if (ext_non_str.get(u) is None and not c_list
                    and u not in core_str):
                core_str.add(u)
                core_str_q.append(u)

    def _drain_string() -> List[int]:
        idx = 0
        newly_dead: List[int] = []
        while idx < len(core_str_q):
            cid = core_str_q[idx]
            idx += 1
            newly_dead.append(cid)
            for pid in core_rev[cid]:
                if pid in core_str:
                    continue
                rk = rule_kind[pid]
                if rk == 2:
                    core_str.add(pid)
                    core_str_q.append(pid)
                elif rk == 3 and ext_non_str.get(pid) is None:
                    core_all_cnt[pid] -= 1
                    if core_all_cnt[pid] == 0:
                        core_str.add(pid)
                        core_str_q.append(pid)
        core_str_q.clear()
        return newly_dead

    _drain_string()

    rem_nodes = [nid for nid in core_nodes if nid not in core_str]
    if rem_nodes:
        # Exact decremental reachability from grounded seeds using a rooted
        # Link-Cut Tree with dual virtual-child aggregates (`sub_cand` for
        # unscanned/spare escape candidates and `sub_wait` for subtree waiters).
        # Every container uses deterministic insertion-ordered dicts so
        # traversal order and operation counts are independent of `id()` hashes.
        idx_of = {u: i + 1 for i, u in enumerate(rem_nodes)}
        node_of = [0] + rem_nodes
        n_rem = len(rem_nodes)

        out_edges: List[List[int]] = [[] for _ in range(n_rem + 1)]
        rev_dense: List[List[int]] = [[] for _ in range(n_rem + 1)]
        is_seed = [False] * (n_rem + 1)
        seeds: List[int] = []
        for i, u in enumerate(rem_nodes, 1):
            if rule_kind[u] == 0 or ext_non_str.get(u) is not None:
                is_seed[i] = True
                seeds.append(i)
            lst: List[int] = []
            for c in core_in[u]:
                ci = idx_of.get(c)
                if ci is not None and ci != i:
                    lst.append(ci)
                    rev_dense[ci].append(i)
            out_edges[i] = lst

        dead = [False] * (n_rem + 1)
        parent = [0] * (n_rem + 1)
        forest_children: List[Dict[int, None]] = [{} for _ in range(n_rem + 1)]

        reached = [False] * (n_rem + 1)
        bfs_q = list(seeds)
        for s in seeds:
            reached[s] = True
        qi = 0
        while qi < len(bfs_q):
            c = bfs_q[qi]
            qi += 1
            for p in rev_dense[c]:
                if not reached[p]:
                    reached[p] = True
                    parent[p] = c
                    forest_children[c][p] = None
                    bfs_q.append(p)

        ch0 = [0] * (n_rem + 1)
        ch1 = [0] * (n_rem + 1)
        fa = [0] * (n_rem + 1)
        self_fresh = [0] * (n_rem + 1)
        vir_fresh = [0] * (n_rem + 1)
        sub_fresh = [0] * (n_rem + 1)
        vf_head = [0] * (n_rem + 1)
        vf_prev = [0] * (n_rem + 1)
        vf_next = [0] * (n_rem + 1)
        vf_par = [0] * (n_rem + 1)
        self_spare = [0] * (n_rem + 1)
        vir_spare = [0] * (n_rem + 1)
        sub_spare = [0] * (n_rem + 1)
        vs_head = [0] * (n_rem + 1)
        vs_prev = [0] * (n_rem + 1)
        vs_next = [0] * (n_rem + 1)
        vs_par = [0] * (n_rem + 1)
        self_wait = [0] * (n_rem + 1)
        vir_wait = [0] * (n_rem + 1)
        sub_wait = [0] * (n_rem + 1)
        vw_head = [0] * (n_rem + 1)
        vw_prev = [0] * (n_rem + 1)
        vw_next = [0] * (n_rem + 1)
        vw_par = [0] * (n_rem + 1)

        def _dll_add(head: List[int], prev: List[int], nxt: List[int],
                     par: List[int], p: int, u: int) -> None:
            old_p = par[u]
            if old_p == p:
                return
            if old_p:
                pr = prev[u]
                nx = nxt[u]
                if pr:
                    nxt[pr] = nx
                else:
                    head[old_p] = nx
                if nx:
                    prev[nx] = pr
            h = head[p]
            prev[u] = 0
            nxt[u] = h
            if h:
                prev[h] = u
            head[p] = u
            par[u] = p

        def _dll_rem(head: List[int], prev: List[int], nxt: List[int],
                     par: List[int], p: int, u: int) -> None:
            if par[u] != p:
                return
            pr = prev[u]
            nx = nxt[u]
            if pr:
                nxt[pr] = nx
            else:
                head[p] = nx
            if nx:
                prev[nx] = pr
            prev[u] = 0
            nxt[u] = 0
            par[u] = 0

        def _is_splay_root(x: int) -> bool:
            p = fa[x]
            return p == 0 or (ch0[p] != x and ch1[p] != x)

        def _pull(x: int) -> None:
            c0 = ch0[x]
            c1 = ch1[x]
            sub_fresh[x] = (self_fresh[x] + vir_fresh[x] + sub_fresh[c0] +
                            sub_fresh[c1])
            sub_spare[x] = (self_spare[x] + vir_spare[x] + sub_spare[c0] +
                            sub_spare[c1])
            sub_wait[x] = (self_wait[x] + vir_wait[x] + sub_wait[c0] +
                           sub_wait[c1])

        def _rotate(x: int) -> None:
            y = fa[x]
            z = fa[y]
            y_is_root = z == 0 or (ch0[z] != y and ch1[z] != y)
            if ch0[y] == x:
                b = ch1[x]
                ch1[x] = y
                ch0[y] = b
            else:
                b = ch0[x]
                ch0[x] = y
                ch1[y] = b
            if b:
                fa[b] = y
            fa[y] = x
            fa[x] = z
            if not y_is_root:
                if ch0[z] == y:
                    ch0[z] = x
                else:
                    ch1[z] = x
            elif z:
                if sub_fresh[y] > 0:
                    _dll_rem(vf_head, vf_prev, vf_next, vf_par, z, y)
                    _dll_add(vf_head, vf_prev, vf_next, vf_par, z, x)
                if sub_spare[y] > 0:
                    _dll_rem(vs_head, vs_prev, vs_next, vs_par, z, y)
                    _dll_add(vs_head, vs_prev, vs_next, vs_par, z, x)
                if sub_wait[y] > 0:
                    _dll_rem(vw_head, vw_prev, vw_next, vw_par, z, y)
                    _dll_add(vw_head, vw_prev, vw_next, vw_par, z, x)
            _pull(y)
            _pull(x)

        def _splay(x: int) -> None:
            while not _is_splay_root(x):
                y = fa[x]
                if not _is_splay_root(y):
                    z = fa[y]
                    if (ch0[z] == y) == (ch0[y] == x):
                        _rotate(y)
                    else:
                        _rotate(x)
                _rotate(x)

        def _access(x: int) -> None:
            last = 0
            cur = x
            while cur:
                _splay(cur)
                old_r = ch1[cur]
                if old_r:
                    fr = sub_fresh[old_r]
                    vir_fresh[cur] += fr
                    if fr > 0:
                        _dll_add(vf_head, vf_prev, vf_next, vf_par, cur, old_r)
                    sr = sub_spare[old_r]
                    vir_spare[cur] += sr
                    if sr > 0:
                        _dll_add(vs_head, vs_prev, vs_next, vs_par, cur, old_r)
                    wr = sub_wait[old_r]
                    vir_wait[cur] += wr
                    if wr > 0:
                        _dll_add(vw_head, vw_prev, vw_next, vw_par, cur, old_r)
                if last:
                    fl = sub_fresh[last]
                    vir_fresh[cur] -= fl
                    _dll_rem(vf_head, vf_prev, vf_next, vf_par, cur, last)
                    sl = sub_spare[last]
                    vir_spare[cur] -= sl
                    _dll_rem(vs_head, vs_prev, vs_next, vs_par, cur, last)
                    wl = sub_wait[last]
                    vir_wait[cur] -= wl
                    _dll_rem(vw_head, vw_prev, vw_next, vw_par, cur, last)
                ch1[cur] = last
                _pull(cur)
                last = cur
                cur = fa[cur]
            _splay(x)

        def _lct_find_root(x: int) -> int:
            _access(x)
            while ch0[x]:
                x = ch0[x]
            _splay(x)
            return x

        def _lct_link(u: int, p: int) -> None:
            _access(u)
            _access(p)
            fa[u] = p
            fu = sub_fresh[u]
            vir_fresh[p] += fu
            if fu > 0:
                _dll_add(vf_head, vf_prev, vf_next, vf_par, p, u)
            su = sub_spare[u]
            vir_spare[p] += su
            if su > 0:
                _dll_add(vs_head, vs_prev, vs_next, vs_par, p, u)
            wu = sub_wait[u]
            vir_wait[p] += wu
            if wu > 0:
                _dll_add(vw_head, vw_prev, vw_next, vw_par, p, u)
            _pull(p)

        def _lct_cut(u: int) -> None:
            _access(u)
            lc = ch0[u]
            if lc:
                fa[lc] = 0
                ch0[u] = 0
                _pull(u)

        def _set_fresh(x: int, val: int) -> None:
            if self_fresh[x] == val:
                return
            _access(x)
            self_fresh[x] = val
            _pull(x)

        def _set_spare(x: int, val: int) -> None:
            if self_spare[x] == val:
                return
            _access(x)
            self_spare[x] = val
            _pull(x)

        def _set_wait(x: int, val: int) -> None:
            if self_wait[x] == val:
                return
            _access(x)
            self_wait[x] = val
            _pull(x)

        def _lct_find_flag(root_x: int, self_arr: List[int], sub_arr: List[int],
                           v_head: List[int]) -> int:
            _splay(root_x)
            if sub_arr[root_x] == 0:
                return 0
            x = root_x
            while True:
                if self_arr[x]:
                    _access(x)
                    return x
                if sub_arr[ch0[x]] > 0:
                    x = ch0[x]
                elif sub_arr[ch1[x]] > 0:
                    x = ch1[x]
                else:
                    x = v_head[x]

        ptr = [0] * (n_rem + 1)
        for i in range(1, n_rem + 1):
            p_i = parent[i]
            if p_i and out_edges[i]:
                out_edges[i] = [c for c in out_edges[i] if c != p_i]
            if reached[i] and not is_seed[i] and out_edges[i]:
                self_fresh[i] = 1
                sub_fresh[i] = 1
        for i in range(1, n_rem + 1):
            if parent[i]:
                _lct_link(i, parent[i])

        for i in range(1, n_rem + 1):
            if not reached[i]:
                dead[i] = True
                u = node_of[i]
                if u not in core_str:
                    core_str.add(u)
                    core_str_q.append(u)

        orphans: Dict[int, None] = {}
        fresh_orphans: Deque[int] = deque()
        spare_orphans: Deque[int] = deque()
        waiting: Dict[int, List[Tuple[int, int]]] = {}
        spare_grounded: List[Deque[int]] = [deque() for _ in range(n_rem + 1)]

        def _kill_dense_batch(newly_dead_orig: List[int]) -> None:
            for u in newly_dead_orig:
                di = idx_of.get(u)
                if di is None or dead[di]:
                    continue
                dead[di] = True
                _set_fresh(di, 0)
                _set_spare(di, 0)
                _set_wait(di, 0)
                orphans.pop(di, None)
                spare_grounded[di].clear()
                waiting.pop(di, None)
                old_p = parent[di]
                if old_p:
                    _lct_cut(di)
                    forest_children[old_p].pop(di, None)
                    parent[di] = 0
                for ch in list(forest_children[di]):
                    if parent[ch] == di:
                        _lct_cut(ch)
                        parent[ch] = 0
                        if not dead[ch] and ch not in orphans:
                            orphans[ch] = None
                            fresh_orphans.append(ch)
                            spare_orphans.append(ch)
                forest_children[di].clear()

        _kill_dense_batch(_drain_string())

        def _attach_one(x: int, g: int, wq: List[Tuple[int, int]]) -> None:
            if stats is not None:
                stats["lct_attaches"] = stats.get("lct_attaches", 0) + 1
            old_p = parent[x]
            if old_p:
                _lct_cut(x)
                forest_children[old_p].pop(x, None)
                parent[x] = 0
                if not dead[old_p]:
                    waiting.setdefault(old_p, []).append((x, old_p))
                    _set_wait(old_p, 1)
            # `x` is now the exact LCT root of its detached subtree `T(x)`.
            # Drain waiters on any node in `T(x)` in O(log n) per waiting node
            # before linking `x` to grounded `g`; skip waiters `p` already
            # inside `T(x)` so a node's own descendants are never re-queued
            # into `spare_grounded[p]` across waves.
            while True:
                w = _lct_find_flag(x, self_wait, sub_wait, vw_head)
                if w == 0:
                    break
                if stats is not None:
                    stats["lct_find_wait"] = stats.get("lct_find_wait", 0) + 1
                _set_wait(w, 0)
                wlist = waiting.pop(w, None)
                if wlist:
                    for p, tgt in wlist:
                        if dead[p] or dead[tgt]:
                            continue
                        if _lct_find_root(p) != x:
                            wq.append((p, tgt))
                            if stats is not None:
                                stats["lct_wakes"] = (
                                    stats.get("lct_wakes", 0) + 1)
            parent[x] = g
            forest_children[g][x] = None
            _lct_link(x, g)
            orphans.pop(x, None)

        def _attach_and_wake(start_x: int, start_g: int) -> None:
            wq: List[Tuple[int, int]] = []
            _attach_one(start_x, start_g, wq)
            wqi = 0
            while wqi < len(wq):
                p, tgt = wq[wqi]
                wqi += 1
                if dead[p] or dead[tgt]:
                    continue
                rt = _lct_find_root(tgt)
                if not (is_seed[rt] and not dead[rt]):
                    continue
                rp = _lct_find_root(p)
                if not is_seed[rp]:
                    _attach_one(p, tgt, wq)
                else:
                    spare_grounded[p].append(tgt)
                    _set_spare(p, 1)

        def _scan_fresh(x: int) -> int:
            edges = out_edges[x]
            pi = ptr[x]
            found = 0
            while pi < len(edges):
                c = edges[pi]
                pi += 1
                if stats is not None:
                    stats["lct_edge_scans"] = (stats.get("lct_edge_scans", 0) +
                                               1)
                if dead[c] or c == parent[x]:
                    continue
                rc = _lct_find_root(c)
                if is_seed[rc] and not dead[rc]:
                    found = c
                    break
                waiting.setdefault(c, []).append((x, c))
                _set_wait(c, 1)
            ptr[x] = pi
            if pi >= len(edges):
                _set_fresh(x, 0)
            return found

        def _scan_spare_step(x: int) -> int:
            sp = spare_grounded[x]
            found = 0
            while sp:
                c = sp.popleft()
                if stats is not None:
                    stats["lct_edge_scans"] = (stats.get("lct_edge_scans", 0) +
                                               1)
                if dead[c] or c == parent[x]:
                    continue
                rc = _lct_find_root(c)
                if is_seed[rc] and not dead[rc]:
                    found = c
                    break
                waiting.setdefault(c, []).append((x, c))
                _set_wait(c, 1)
                # Stop after 1 live ungrounded edge so sibling orphans advance
                # in round-robin instead of one orphan draining O(n) ungrounded
                # spare edges before its target hub re-grounds.
                break
            if not sp:
                _set_spare(x, 0)
            return found

        while orphans:
            # Pass 1: exhaust fresh unscanned edges (strict O(|E|) total) across
            # ALL active fresh orphans before consulting recycled `spare_grounded`
            # queues, so hubs with fresh grounded edges always re-ground before
            # dependent orphans touch their spare queues.
            while fresh_orphans:
                r = fresh_orphans.popleft()
                if r not in orphans or dead[r]:
                    continue
                if stats is not None:
                    stats["lct_orphan_visits"] = (
                        stats.get("lct_orphan_visits", 0) + 1)
                while r in orphans:
                    x = _lct_find_flag(r, self_fresh, sub_fresh, vf_head)
                    if x == 0:
                        break
                    if stats is not None:
                        stats["lct_find_cand"] = (
                            stats.get("lct_find_cand", 0) + 1)
                    found = _scan_fresh(x)
                    if found:
                        _attach_and_wake(x, found)
            if not orphans:
                break
            # Pass 2: round-robin 1 live spare edge per active spare orphan so
            # multi-layer orphan chains ground bottom-up without O(n^2) cross-wave
            # wakes or re-scanning orphans that have no spare edges left.
            if spare_orphans:
                r = spare_orphans.popleft()
                if r not in orphans or dead[r]:
                    continue
                if stats is not None:
                    stats["lct_orphan_visits"] = (
                        stats.get("lct_orphan_visits", 0) + 1)
                x = r if self_spare[r] else _lct_find_flag(
                    r, self_spare, sub_spare, vs_head)
                if x == 0:
                    continue
                if stats is not None:
                    stats["lct_find_cand"] = (stats.get("lct_find_cand", 0) + 1)
                found = _scan_spare_step(x)
                if found:
                    _attach_and_wake(x, found)
                if r in orphans and not dead[r]:
                    spare_orphans.append(r)
                continue
            # Collect all remaining ungrounded nodes once and resolve every
            # node reachable from a grounded seed (e.g. via a previously
            # dropped same-tree waiter whose descendant later detached) in a
            # single O(|ungrounded| + |E(ungrounded)|) batch reverse BFS, then
            # immediately kill every remaining unreachable node.
            ungrounded: List[int] = []
            ungrounded_set: Set[int] = set()
            ustk = list(orphans)
            while ustk:
                cur = ustk.pop()
                if dead[cur] or cur in ungrounded_set:
                    continue
                ungrounded.append(cur)
                ungrounded_set.add(cur)
                for ch in forest_children[cur]:
                    if not dead[ch]:
                        ustk.append(ch)
            rescued_q: List[int] = []
            rescued: Set[int] = set()

            def _mark_subtree_rescued(root_n: int) -> None:
                mstk = [root_n]
                while mstk:
                    m = mstk.pop()
                    if m in ungrounded_set and m not in rescued and not dead[m]:
                        rescued.add(m)
                        rescued_q.append(m)
                        for ch in forest_children[m]:
                            if not dead[ch]:
                                mstk.append(ch)

            for x in ungrounded:
                if x in rescued or dead[x]:
                    continue
                rx = _lct_find_root(x)
                if is_seed[rx] and not dead[rx]:
                    _mark_subtree_rescued(x)
                    continue
                for c in out_edges[x]:
                    if stats is not None:
                        stats["lct_fallback_scans"] = (
                            stats.get("lct_fallback_scans", 0) + 1)
                    if not dead[c] and c not in ungrounded_set:
                        rc = _lct_find_root(c)
                        if is_seed[rc] and not dead[rc]:
                            _attach_and_wake(x, c)
                            _mark_subtree_rescued(x)
                            break
            rqi = 0
            while rqi < len(rescued_q):
                c = rescued_q[rqi]
                rqi += 1
                for p in rev_dense[c]:
                    if p in ungrounded_set and p not in rescued and not dead[p]:
                        if stats is not None:
                            stats["lct_fallback_scans"] = (
                                stats.get("lct_fallback_scans", 0) + 1)
                        rp = _lct_find_root(p)
                        if not is_seed[rp]:
                            _attach_and_wake(p, c)
                        _mark_subtree_rescued(p)
            truly_dead = [
                x for x in ungrounded
                if not dead[x] and not is_seed[_lct_find_root(x)]
            ]
            if truly_dead:
                if stats is not None:
                    stats["lct_orphan_kills"] = (
                        stats.get("lct_orphan_kills", 0) + len(truly_dead))
                for x in truly_dead:
                    u = node_of[x]
                    if u not in core_str:
                        core_str.add(u)
                        core_str_q.append(u)
                _kill_dense_batch(_drain_string())

    is_string = {
        u
        for u in all_nodes if ref_rep[u] == 0 or ref_rep[u] in core_str
    }
    for nid in is_string:
        if nid in non_none:
            cache[(nid, root_id)] = "string"

    live = {u for u in all_nodes if u not in is_string}
    if not live:
        return

    # Step 4: Exact non-string types on the out-degree-<=1 primary functional graph.
    # First resolve every node whose primary path terminates acyclically so
    # cycle-breaking sees each solved node's exact primary type (matching the
    # result if that node had been cached in an earlier SCC).
    primary_val: Dict[int, str] = {}
    primary_next: Dict[int, int] = {}
    for nid in live:
        if rule_kind[nid] == 0:
            primary_val[nid] = fixed_val[nid]
        else:
            for is_ext, item in ordered_children[nid]:
                if is_ext:
                    primary_val[nid] = item
                    break
                if item in live:
                    primary_next[nid] = item
                    break

    cyclic_groups: List[Tuple[List[int], List[int]]] = []
    visited_p: Set[int] = set(primary_val.keys())
    for start in live:
        if start in visited_p:
            continue
        path: List[int] = []
        pos: Dict[int, int] = {}
        cur = start
        while cur not in visited_p and cur not in pos:
            pos[cur] = len(path)
            path.append(cur)
            cur = primary_next[cur]
        if cur in primary_val:
            resolved = primary_val[cur]
            for v in path:
                primary_val[v] = resolved
                visited_p.add(v)
        else:
            for v in path:
                visited_p.add(v)
            if cur in pos:
                cyclic_groups.append((path, path[pos[cur]:]))
            else:
                # Reaches an already-recorded cyclic group; resolve after cycles.
                cyclic_groups.append((path, []))

    if cyclic_groups:
        # Compute canonical shortest-path seed types for unresolved cycle nodes,
        # seeding from already-resolved primary_val nodes and direct external
        # non-string branches on unresolved nodes.
        seed_type: Dict[int, str] = dict(primary_val)
        frontier: List[int] = list(primary_val.keys())
        for nid in live:
            if nid not in seed_type and rule_kind[nid] in (2, 3):
                ext_t = ext_non_str.get(nid)
                if ext_t is not None:
                    seed_type[nid] = ext_t
                    frontier.append(nid)

        while frontier:
            next_map: Dict[int, str] = {}
            for cid in frontier:
                ct = seed_type[cid]
                for pid in rev_edges[cid]:
                    if pid in live and pid not in seed_type:
                        prev = next_map.get(pid)
                        if prev is None or ct < prev:
                            next_map[pid] = ct
            for pid, pt in next_map.items():
                seed_type[pid] = pt
            frontier = list(next_map.keys())

        for path, cyc in cyclic_groups:
            if cyc:
                resolved = min(seed_type[v] for v in cyc)
                for v in path:
                    primary_val[v] = resolved
        for path, cyc in cyclic_groups:
            if not cyc:
                cur = primary_next[path[-1]]
                while cur not in primary_val:
                    cur = primary_next[cur]
                resolved = primary_val[cur]
                for v in path:
                    primary_val[v] = resolved

    for nid in live:
        if nid in non_none:
            cache[(nid, root_id)] = primary_val[nid]


# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/function_call/utils.py
def infer_type_from_json_schema(
    schema: Dict[str, Any],
    root: Optional[Dict[str, Any]] = None,
    *,
    cache: Optional[Dict[Tuple[int, int], Optional[str]]] = None,
) -> Optional[str]:
    """Infer the primary type of a parameter from JSON Schema.

    Supports complex JSON Schema structures including:
    - Direct type field (including type arrays)
    - $ref: a local reference such as ``#/$defs/Name`` or
      ``#/definitions/Name``, resolved against ``root``, the tool's whole
      parameters schema; a reference that does not resolve gives no type
    - anyOf/oneOf: parameter can be any of multiple types
    - enum: parameter must be one of enum values
    - allOf: parameter must satisfy all type definitions
    - properties: inferred as object type
    - items: inferred as array type

    Uses iterative Tarjan SCC decomposition in reverse topological order so
    deeply nested or cyclic schemas cannot hit Python's recursion limit.
    Acyclic DAGs and non-alternating cyclic schemas run in O(|V| + |E|) time
    and O(|V|) cache memory across all queries; alternating cyclic
    ``anyOf``/``allOf`` SCCs converge to an exact fixed point in
    O((W + 1) * (|V_c| + |E_c|)) time for W ungrounded-cycle death waves.
    Every solved node is cached under ``(id(node), id(root)) -> Optional[str]``
    with no retained references to ``root`` or its subschemas.
    The cache must only be reused while ``root`` and its subschemas remain
    alive and unmutated.

    Returns None when the schema gives no type.
    """
    if not isinstance(schema, dict):
        return None
    if cache is None:
        cache = {}
    root_id = id(root)
    start_id = id(schema)
    key = (start_id, root_id)
    if key in cache:
        return cache[key]
    direct = _direct_schema_type(schema)
    if direct is not None:
        cache[key] = direct
        return direct

    index_of: Dict[int, int] = {}
    low_of: Dict[int, int] = {}
    on_stack: Set[int] = set()
    tarjan_stack: List[Dict[str, Any]] = []
    self_loop: Set[int] = set()
    resolved_refs: Dict[int, Any] = {}
    cur_idx = 0

    def _children(node: Dict[str, Any]) -> List[Dict[str, Any]]:
        if _direct_schema_type(node) is not None:
            return []
        out: List[Dict[str, Any]] = []
        if "$ref" in node:
            nid = id(node)
            target = _resolve_local_ref(node["$ref"], root)
            resolved_refs[nid] = target
            if isinstance(target, dict):
                out.append(target)
        if "anyOf" in node or "oneOf" in node:
            sub = node.get("anyOf") or node.get("oneOf")
            if isinstance(sub, list):
                for s in sub:
                    if isinstance(s, dict):
                        out.append(s)
        if "enum" in node and isinstance(node["enum"], list):
            return out
        if "allOf" in node and isinstance(node["allOf"], list):
            for s in node["allOf"]:
                if isinstance(s, dict):
                    out.append(s)
        return out

    def _eval_acyclic(node: Dict[str, Any]) -> Optional[str]:
        direct_t = _direct_schema_type(node)
        if direct_t is not None:
            return direct_t
        nid = id(node)
        if "$ref" in node:
            target = resolved_refs.get(nid)
            if isinstance(target, dict):
                tv = cache.get((id(target), root_id))
                if tv:
                    return tv
        if "anyOf" in node or "oneOf" in node:
            sub = node.get("anyOf") or node.get("oneOf")
            if isinstance(sub, list):
                first_t: Optional[str] = None
                for s in sub:
                    if isinstance(s, dict):
                        sv = cache.get((id(s), root_id))
                        if sv == "string":
                            return "string"
                        if sv and first_t is None:
                            first_t = sv
                if first_t is not None:
                    return first_t
        if "enum" in node and isinstance(node["enum"], list):
            return _infer_enum_type(node["enum"])
        if "allOf" in node and isinstance(node["allOf"], list):
            for s in node["allOf"]:
                if isinstance(s, dict):
                    sv = cache.get((id(s), root_id))
                    if sv and sv != "string":
                        return sv
            return "string"
        if "properties" in node:
            return "object"
        if "items" in node:
            return "array"
        return None

    dfs: List[List[Any]] = []
    index_of[start_id] = cur_idx
    low_of[start_id] = cur_idx
    cur_idx += 1
    on_stack.add(start_id)
    tarjan_stack.append(schema)
    dfs.append([schema, start_id, _children(schema), 0])

    while dfs:
        fr = dfs[-1]
        node = fr[0]
        nid = fr[1]
        children = fr[2]
        idx = fr[3]
        if idx < len(children):
            ch = children[idx]
            fr[3] = idx + 1
            cid = id(ch)
            if cid == nid:
                self_loop.add(nid)
                continue
            if (cid, root_id) in cache:
                continue
            if cid not in index_of:
                cdt = _direct_schema_type(ch)
                if cdt is not None:
                    cache[(cid, root_id)] = cdt
                    continue
                index_of[cid] = cur_idx
                low_of[cid] = cur_idx
                cur_idx += 1
                on_stack.add(cid)
                tarjan_stack.append(ch)
                dfs.append([ch, cid, _children(ch), 0])
            elif cid in on_stack and index_of[cid] < low_of[nid]:
                low_of[nid] = index_of[cid]
        else:
            dfs.pop()
            if dfs:
                pid = dfs[-1][1]
                if low_of[nid] < low_of[pid]:
                    low_of[pid] = low_of[nid]
            if low_of[nid] == index_of[nid]:
                comp: List[Dict[str, Any]] = []
                comp_ids: Set[int] = set()
                while True:
                    w = tarjan_stack.pop()
                    wid = id(w)
                    on_stack.discard(wid)
                    comp.append(w)
                    comp_ids.add(wid)
                    if wid == nid:
                        break
                if len(comp) == 1 and nid not in self_loop:
                    cache[(nid, root_id)] = _eval_acyclic(node)
                else:
                    _solve_scc(comp, comp_ids, resolved_refs, cache, root_id)

    return cache[key]
