"""Compiled kernels of the compaction solver. All are serial, so results are deterministic.

Problem: the solver evaluates the energy, the areas, the distances between boundaries and the linear system many
thousands of times. Plain Python loops over vertices are too slow, so these inner loops are compiled with numba
(``njit``). The functions have no state; ``problem.py`` and ``solver.py`` call them and explain what the numbers
mean. Arrays are indexed by vertex (``X[i]`` is the position of vertex i), by directed ring edge (``ei[k]`` to
``ej[k]`` is edge k of some ring and ``ep[k]`` the part that owns it) or by arc.
"""

import numpy as np
from numba import njit

# Features closer than CONTACT spacings are tied together in the smoothing metric (``saddle_matrix``). It is ten times
# the smallest step that the line search of ``solver.solve`` tries: features further apart cannot stall it.
CONTACT = 1e-3

# coast edges in a box, and boxes in a larger box, of the search of ``lost_land_energy``
BLOCK = 16


@njit(cache=True)
def _dist(px, py, ax, ay, bx, by):
    """Distance of the point p from the segment ab. t is the position of the closest point of the line along the
    segment (0 at a, 1 at b), limited to the segment."""
    ux, uy = bx - ax, by - ay
    vx, vy = px - ax, py - ay
    t = (vx * ux + vy * uy) / max(ux * ux + uy * uy, 1e-300)
    t = min(max(t, 0.0), 1.0)
    dx, dy = vx - t * ux, vy - t * uy
    return np.sqrt(dx * dx + dy * dy)


@njit(cache=True)
def pair_dist(X, p, sa, sb):
    """Distance of vertex p[k] from the segment (sa[k], sb[k])."""
    d = np.empty(len(p))
    for k in range(len(p)):
        i, a, b = p[k], sa[k], sb[k]
        d[k] = _dist(X[i, 0], X[i, 1], X[a, 0], X[a, 1], X[b, 0], X[b, 1])
    return d


@njit(cache=True)
def clearance(X, p, sa, sb, h):
    """Distance of each vertex to the nearest feature of its vertex-segment pairs, capped at h, and the pair
    distances. A feature is the other point or segment of a pair: a vertex gets the distance of the pairs in which it
    is the point or an end of the segment."""
    d = pair_dist(X, p, sa, sb)
    cv = np.full(len(X), h)
    for k in range(len(p)):
        for v in (p[k], sa[k], sb[k]):  # the point and both ends of the segment
            if d[k] < cv[v]:
                cv[v] = d[k]
    return cv, d


@njit(cache=True)
def unsafe(D, X, p, sa, sb, d, small):
    """Pairs that a step could bring to cross. A pair that does not move is safe. Returns (count, mask, relative
    displacement).

    D is the displacement of every vertex and X its position. The relative displacement of a pair is the larger of the
    distances between the displacement of the point and each of the two displacements of the segment ends. If it is
    smaller than 0.9 of the distance of the pair, the point cannot reach the segment. Example: a vertex 0.2 from an
    edge, moved by (0.05, 0) while the edge ends stay put, has a relative displacement of 0.05 < 0.9 * 0.2: safe. Moved
    by 0.2 in any direction it is unsafe.

    That asks both ends of the segment to move with the point, also an end that is far from it. For a point of a ring
    far smaller than the mesh spacing this stops the step: a point 1 m from a segment 50 km long would hold the far end
    of the segment to 1 m. A pair marked in ``small`` is therefore also safe if the point moves little relative to the
    point of the segment nearest to it, and the segment turns and stretches little: with that relative displacement r
    (of the point against the nearest point, at the fraction t of the segment), the difference e of the displacements of
    the two ends and the length L of the segment, (|r| / d)**2 + (|e| / L)**2 < 0.81. A point of the segment at a
    distance x from the nearest one is then at least sqrt(d**2 + x**2) from the point and moves less than 0.9 of that
    relative to it.
    """
    bad = np.zeros(len(p), np.bool_)
    rel = np.empty(len(p))
    n = 0
    for k in range(len(p)):
        i, a, b = p[k], sa[k], sb[k]
        x, y = D[i, 0], D[i, 1]
        r1 = (x - D[a, 0]) ** 2 + (y - D[a, 1]) ** 2
        r2 = (x - D[b, 0]) ** 2 + (y - D[b, 1]) ** 2
        r = np.sqrt(max(r1, r2))
        rel[k] = r
        if r >= 0.9 * d[k] and r > 0.0:
            if small[k]:
                ux, uy = X[b, 0] - X[a, 0], X[b, 1] - X[a, 1]
                L2 = max(ux * ux + uy * uy, 1e-300)
                t = min(max(((X[i, 0] - X[a, 0]) * ux + (X[i, 1] - X[a, 1]) * uy) / L2, 0.0), 1.0)
                nx = x - (1 - t) * D[a, 0] - t * D[b, 0]
                ny = y - (1 - t) * D[a, 1] - t * D[b, 1]
                stretch = (D[b, 0] - D[a, 0]) ** 2 + (D[b, 1] - D[a, 1]) ** 2
                if (nx * nx + ny * ny) / d[k] ** 2 + stretch / L2 < 0.81:
                    continue
            bad[k] = True
            n += 1
    return n, bad, rel


@njit(cache=True)
def damping(n, p, sa, sb, d, bad, rel):
    """Factor per vertex that shrinks the step of the vertices in unsafe pairs."""
    fac = np.ones(n)
    for k in range(len(p)):
        if bad[k]:
            r = 0.6 * d[k] / rel[k]
            for v in (p[k], sa[k], sb[k]):
                if r < fac[v]:
                    fac[v] = r
    return fac


@njit(cache=True)
def max_norm(D):
    """Length of the longest row vector of D."""
    m = 0.0
    for i in range(len(D)):
        m = max(m, D[i, 0] ** 2 + D[i, 1] ** 2)
    return np.sqrt(m)


@njit(cache=True)
def nearest_offset(P, start, cand, A, B):
    """Offset of each point from its nearest candidate segment (the vector from the nearest point of the segment to the
    point); the candidates of point i are the segments cand[start[i]:start[i + 1]], with ends A[j] and B[j]."""
    out = np.empty_like(P)
    for i in range(len(P)):
        best = np.inf
        for k in range(start[i], start[i + 1]):
            j = cand[k]
            ux, uy = B[j, 0] - A[j, 0], B[j, 1] - A[j, 1]
            vx, vy = P[i, 0] - A[j, 0], P[i, 1] - A[j, 1]
            t = (vx * ux + vy * uy) / max(ux * ux + uy * uy, 1e-300)
            t = min(max(t, 0.0), 1.0)
            dx, dy = vx - t * ux, vy - t * uy
            s = dx * dx + dy * dy
            if s < best:
                best = s
                out[i, 0], out[i, 1] = dx, dy
    return out


@njit(cache=True)
def part_area(X, ei, ej, ep, n_parts):
    """Signed area of each polygon part from its directed ring edges."""
    A = np.zeros(n_parts)
    for k in range(len(ei)):
        i, j = ei[k], ej[k]
        A[ep[k]] += X[i, 0] * X[j, 1] - X[j, 0] * X[i, 1]
    return 0.5 * A


@njit(cache=True)
def arc_lengths(X, a, b, row, n_arcs):
    """Length of every arc: the sum of the lengths of its segments (a[k], b[k]), where row[k] is the arc of
    segment k."""
    out = np.zeros(n_arcs)
    for k in range(len(a)):
        out[row[k]] += np.sqrt((X[b[k], 0] - X[a[k], 0]) ** 2 + (X[b[k], 1] - X[a[k], 1]) ** 2)
    return out


@njit(cache=True)
def energy(
    X,
    anchor,
    Av,
    ei,
    ej,
    fe,
    strength,
    norm,
    arc_a,
    arc_b,
    arc_row,
    arc_min,
    n_regions,
):
    """Energy of the mesh and its gradient: the pull to the original positions, the boundary tension and a barrier
    that keeps every arc longer than arc_min. The pull of the coast is :func:`coast_energy`."""
    # Every term below is added to the value and to the gradient g (derivative with respect to each vertex).
    n = len(X)
    g = np.zeros_like(X)
    # Tension: sum of weighted edge lengths, divided by norm. The derivative of the length of an edge is the unit vector
    # along it, with opposite signs at its two ends.
    Ec = 0.0
    cs = strength / norm
    for k in range(len(ei)):
        i, j = ei[k], ej[k]
        dx, dy = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1]
        L = np.sqrt(dx * dx + dy * dy)
        Ec += fe[k] * L
        w = cs * fe[k] / max(L, 1e-300)
        g[j, 0] += w * dx
        g[j, 1] += w * dy
        g[i, 0] -= w * dx
        g[i, 1] -= w * dy
    Ec /= norm
    # Position term: mean over all n vertices of the squared displacement from the anchor, divided by the area scale Av
    # at the vertex. ca is the factor that turns the values into gradients ((1 - strength) times 2 / n, the 2 from the
    # derivative of a square).
    Ea = 0.0
    ca = (1 - strength) / n * 2
    for v in range(n):
        dx, dy = X[v, 0] - anchor[v, 0], X[v, 1] - anchor[v, 1]
        Ea += (dx * dx + dy * dy) / Av[v]
        g[v, 0] += ca * dx / Av[v]
        g[v, 1] += ca * dy / Av[v]
    Ea /= n
    # Barrier: an arc shorter than twice its minimum length arc_min gets a penalty that grows with the square of the
    # shortfall, 10 * (1 - length / (2 * arc_min)) ** 2 per arc, divided by the number of regions. It keeps borders
    # that must stay from vanishing, and holds a border that may be released at its release length until the engine
    # releases it.
    AL = arc_lengths(X, arc_a, arc_b, arc_row, len(arc_min))
    Eb = 0.0
    cb = np.zeros(len(arc_min))
    for i in range(len(arc_min)):
        viol = max(0.0, 1 - AL[i] / (2 * arc_min[i]))
        Eb += viol * viol
        cb[i] = -10.0 * 2 * viol / (2 * arc_min[i]) / n_regions
    Eb = 10.0 * Eb / n_regions
    for k in range(len(arc_a)):
        c = cb[arc_row[k]]
        if c != 0.0:
            a, b = arc_a[k], arc_b[k]
            dx, dy = X[b, 0] - X[a, 0], X[b, 1] - X[a, 1]
            L = max(np.sqrt(dx * dx + dy * dy), 1e-300)
            g[b, 0] += c * dx / L
            g[b, 1] += c * dy / L
            g[a, 0] -= c * dx / L
            g[a, 1] -= c * dy / L
    return (1 - strength) * Ea + strength * Ec + Eb, g


@njit(cache=True)
def coast_energy(X, a, b, t, weight, offset):
    """Pull of the coast to the original outline and its gradient.

    Sample k lies at the fraction t[k] of the coast edge from vertex a[k] to b[k], and offset[k] is its offset from the
    outline. It adds weight[k] * length * |offset[k]|^2, with the length of its edge. With the weights of a quadrature
    rule this is the integral of the squared distance along the coast, which does not depend on where the vertices lie
    on it.
    """
    E = 0.0
    g = np.zeros_like(X)
    for k in range(len(a)):
        i, j = a[k], b[k]
        dx, dy = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1]
        L = np.sqrt(dx * dx + dy * dy)
        square = offset[k, 0] ** 2 + offset[k, 1] ** 2
        E += weight[k] * L * square
        # the offset changes with the two ends, in the shares of the sample, and so does the length
        along = weight[k] * square / max(L, 1e-300)
        for d in range(2):
            pull = 2 * weight[k] * L * offset[k, d]
            u = dx if d == 0 else dy
            g[i, d] += (1 - t[k]) * pull - along * u
            g[j, d] += t[k] * pull + along * u
    return E, g


@njit(cache=True)
def _boxes(lower, upper, start):
    """Bounding boxes of the blocks of ``BLOCK`` consecutive items, the items of each group (``start``) on their own.
    Returns (lower corners, upper corners, first item of every block followed by the number of items, first block of
    every group followed by the number of blocks)."""
    groups = len(start) - 1
    block_start = np.zeros(groups + 1, np.int64)
    for i in range(groups):
        block_start[i + 1] = block_start[i] + (start[i + 1] - start[i] + BLOCK - 1) // BLOCK
    n = block_start[groups]
    low, high = np.empty((n, 2)), np.empty((n, 2))
    first = np.empty(n + 1, np.int64)
    first[n] = start[groups]
    for i in range(groups):
        for b in range(block_start[i], block_start[i + 1]):
            k0 = start[i] + (b - block_start[i]) * BLOCK
            k1 = min(k0 + BLOCK, start[i + 1])
            first[b] = k0
            for d in range(2):
                low[b, d] = lower[k0:k1, d].min()
                high[b, d] = upper[k0:k1, d].max()
    return low, high, first, block_start


@njit(cache=True)
def _box_square(px, py, low, high, k):
    """Squared distance of the point p from box k."""
    dx = max(low[k, 0] - px, px - high[k, 0], 0.0)
    dy = max(low[k, 1] - py, py - high[k, 1], 0.0)
    return dx * dx + dy * dy


@njit(cache=True)
def _square_offset(X, i, j, px, py):
    """Squared distance of the point p from the segment from vertex i to j, and the position of the nearest point."""
    ux, uy = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1]
    vx, vy = px - X[i, 0], py - X[i, 1]
    t = min(max((vx * ux + vy * uy) / max(ux * ux + uy * uy, 1e-300), 0.0), 1.0)
    return (vx - t * ux) ** 2 + (vy - t * uy) ** 2, t


@njit(cache=True)
def chain_order(a, b, n):
    """Order of the edges (a[k], b[k]) over n vertices in which each edge is followed by one that starts where it ends,
    as long as there is one, so that edges that follow each other are close and connected."""
    first, following = np.full(n, -1), np.full(len(a), -1)  # the edges that start at a vertex
    for k in range(len(a) - 1, -1, -1):
        following[k] = first[a[k]]
        first[a[k]] = k
    order = np.empty(len(a), np.int64)
    used = np.zeros(len(a), np.bool_)
    count = 0
    for start in range(len(a)):
        k = start
        while k >= 0 and not used[k]:
            order[count] = k
            used[k] = True
            count += 1
            k = first[b[k]]
            while k >= 0 and used[k]:
                k = following[k]
    return order


@njit(cache=True)
def _chains(a, b, first):
    """Whether the edges of each box (from ``first``) are one connected chain."""
    out = np.ones(len(first) - 1, np.bool_)
    for i in range(len(first) - 1):
        for k in range(first[i], first[i + 1] - 1):
            if b[k] != a[k + 1]:
                out[i] = False
    return out


@njit(cache=True)
def lost_land_energy(X, a, b, start, P, land, weight, nearest):
    """Pull of the coast toward the points of the original outline that no land covers, and its gradient.

    The coast of landmass i are the edges from vertex a[k] to b[k] with start[i] <= k < start[i + 1]; the land is on
    their left. Point s of the landmass land[s] is covered if the winding number of these edges around it is not zero,
    and then counts nothing. Otherwise it adds weight[s] times its squared distance from the nearest of these edges. A
    point of weight zero and a landmass without edges count nothing.

    The edges are searched through boxes around ``BLOCK`` consecutive edges and around ``BLOCK`` such boxes, built for
    every call, so the edges of a landmass should be ordered along its coast (:func:`chain_order`). For the winding
    number, a box whose edges are one chain and lie wholly to the right of the point counts by the ends of the chain. ``nearest`` holds for every point the edge found at the last call (-1 for none), from which the search
    starts, and is updated in place.
    """
    lower, upper = np.empty((len(a), 2)), np.empty((len(a), 2))
    for k in range(len(a)):
        for d in range(2):
            lower[k, d] = min(X[a[k], d], X[b[k], d])
            upper[k, d] = max(X[a[k], d], X[b[k], d])
    low, high, first, blocks = _boxes(lower, upper, start)
    top_low, top_high, top_first, tops = _boxes(low, high, blocks)
    chain = _chains(a, b, first)
    top_chain = np.ones(len(top_first) - 1, np.bool_)
    for top in range(len(top_first) - 1):
        for box in range(top_first[top], top_first[top + 1]):
            if not chain[box] or (box > top_first[top] and b[first[box] - 1] != a[first[box]]):
                top_chain[top] = False
    E = 0.0
    g = np.zeros_like(X)
    for s in range(len(P)):
        px, py = P[s, 0], P[s, 1]
        i = land[s]
        if weight[s] == 0 or start[i] == start[i + 1]:
            continue
        # winding number: the edges that a ray from the point toward +x crosses, counted with their direction
        winding = 0
        for top in range(tops[i], tops[i + 1]):
            if not (top_low[top, 1] <= py <= top_high[top, 1] and px < top_high[top, 0]):
                continue
            k0, k1 = top_first[top], top_first[top + 1]
            if px < top_low[top, 0] and top_chain[top]:  # a chain wholly to the right: its two ends decide
                winding += int(X[b[first[k1] - 1], 1] > py) - int(X[a[first[k0]], 1] > py)
                continue
            for box in range(k0, k1):
                if not (low[box, 1] <= py <= high[box, 1] and px < high[box, 0]):
                    continue
                if px < low[box, 0] and chain[box]:
                    winding += int(X[b[first[box + 1] - 1], 1] > py) - int(X[a[first[box]], 1] > py)
                    continue
                for k in range(first[box], first[box + 1]):
                    ax, ay, bx, by = X[a[k], 0], X[a[k], 1], X[b[k], 0], X[b[k], 1]
                    if (ay > py) != (by > py) and px < ax + (py - ay) / (by - ay) * (bx - ax):
                        winding += 1 if by > ay else -1
        if winding != 0:
            continue
        best, t, edge = np.inf, 0.0, -1
        k = nearest[s]
        if start[i] <= k < start[i + 1]:
            best, t = _square_offset(X, a[k], b[k], px, py)
            edge = k
        for top in range(tops[i], tops[i + 1]):
            if _box_square(px, py, top_low, top_high, top) >= best:
                continue
            for box in range(top_first[top], top_first[top + 1]):
                if _box_square(px, py, low, high, box) >= best:
                    continue
                for k in range(first[box], first[box + 1]):
                    square, u = _square_offset(X, a[k], b[k], px, py)
                    if square < best:
                        best, t, edge = square, u, k
        if edge < 0:  # no finite distance
            continue
        nearest[s] = edge
        v, w = a[edge], b[edge]
        E += weight[s] * best
        for d in range(2):
            pull = -2 * weight[s] * (P[s, d] - (1 - t) * X[v, d] - t * X[w, d])
            g[v, d] += (1 - t) * pull
            g[w, d] += t * pull
    return E, g


@njit(cache=True)
def floor_energy(X, ei, ej, coast_edge, er, F, C0, c):
    """Coast floor penalty, its gradient and the coast length of every region.

    The coast length C of region r is C0[r] (its islands) plus the lengths of the ring edges k with coast_edge[k] and
    er[k] == r. A region with F > 0 and C < F adds c * (F - C), a linear hinge: it pulls every coast edge of the region
    outward with the constant force c per unit length, and is zero once C reaches F. At C = F the hinge has a kink;
    the gradient there is taken from the side without penalty (zero).
    """
    n_regions = len(F)
    C = C0.copy()
    for k in range(len(ei)):
        if coast_edge[k]:
            i, j = ei[k], ej[k]
            C[er[k]] += np.sqrt((X[j, 0] - X[i, 0]) ** 2 + (X[j, 1] - X[i, 1]) ** 2)
    E = 0.0
    dEdC = np.zeros(n_regions)
    for r in range(n_regions):
        if F[r] > 0 and C[r] < F[r]:
            s = (F[r] - C[r]) / F[r]  # relative shortfall; F * s is the missing length
            E += c * F[r] * s
            dEdC[r] = -c
    g = np.zeros_like(X)
    for k in range(len(ei)):
        if coast_edge[k] and dEdC[er[k]] != 0.0:
            i, j = ei[k], ej[k]
            dx, dy = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1]
            L = max(np.sqrt(dx * dx + dy * dy), 1e-300)
            w = dEdC[er[k]] / L
            g[j, 0] += w * dx
            g[j, 1] += w * dy
            g[i, 0] -= w * dx
            g[i, 1] -= w * dy
    return E, g, C


@njit(cache=True)
def saddle_matrix(X, cv, h, ua, ub, Av, ei, eprev, ej, ep, Tp, n_parts, sig, pp, pa, pb, pd):
    """Entries of the saddle-point matrix [[sig kron(H, I2), J^T], [J, -1e-12 I]] over the free vertices (x and y
    interleaved). H is the smoothing metric and J the area Jacobian with rows scaled to unit length. Vertices that
    are pinned against another feature are not free. (pp, pa, pb, pd) are the vertex-segment pairs and their
    distances; vertex numbers from len(X) on are fixed. Returns (rows, cols, values, size, free vertices,
    constrained parts, row scales)."""
    # H, the smoothing metric, is a graph Laplacian on the edges (weight 1 / length squared, so short edges are stiff)
    # plus a diagonal 1 / Av. A displacement that differs a lot between neighbors is expensive in this metric.
    # Features that almost touch without sharing an edge are neighbors in it as well: a vertex closer than CONTACT * h
    # to a segment is tied to both its ends with a weight that grows as 1 / distance, so that it moves relative to them
    # by about its distance, as the step test of ``unsafe`` requires. J is the Jacobian of the part areas: moving
    # vertex v changes the area of a part by half the vector between its neighbors in the ring, turned by 90 degrees
    # (the derivative of the shoelace area).
    n = len(X)
    m = len(ua)
    # squared length of every undirected edge (el2) and the length of the shortest edge at each vertex (lv)
    el2 = np.empty(m)
    lv = np.full(n, np.inf)
    for k in range(m):
        a, b = ua[k], ub[k]
        d2 = (X[a, 0] - X[b, 0]) ** 2 + (X[a, 1] - X[b, 1]) ** 2
        el2[k] = d2
        e = np.sqrt(d2)
        if e < lv[a]:
            lv[a] = e
        if e < lv[b]:
            lv[b] = e
    # free vertices: those whose clearance is more than 1 % of the shorter of their shortest edge and the spacing
    idx = -np.ones(n, np.int64)
    nf = 0
    for v in range(n):
        if cv[v] > 0.01 * min(lv[v], h):
            idx[v] = nf
            nf += 1
    # idx maps a vertex to its position among the free vertices (-1 if pinned); free is the inverse map
    free = np.empty(nf, np.int64)
    for v in range(n):
        if idx[v] >= 0:
            free[idx[v]] = v
    # Jacobian entries per ring occurrence (free vertices only) and row norms. Rows are scaled to unit length so that
    # parts of very different size are equally weighted.
    ne = len(ei)
    jx = np.zeros(ne)
    jy = np.zeros(ne)
    nrm = np.zeros(n_parts)
    for k in range(ne):
        v = ei[k]
        if idx[v] < 0:
            continue
        p = ep[k]
        nx, px = ej[k], eprev[k]
        jx[k] = 0.5 * (X[nx, 1] - X[px, 1]) / Tp[p]
        jy[k] = 0.5 * (X[px, 0] - X[nx, 0]) / Tp[p]
        nrm[p] += jx[k] ** 2 + jy[k] ** 2
    nrm = np.sqrt(nrm)
    med = np.median(nrm)
    # arow: constraint row of each part (-1 for none); act: the inverse map; rowscale: factor that makes a row unit length
    arow = -np.ones(n_parts, np.int64)
    na = 0
    for p in range(n_parts):
        if nrm[p] > 1e-6 * med:  # parts without a free vertex have no constraint row
            arow[p] = na
            na += 1
    act = np.empty(na, np.int64)
    rowscale = np.empty(na)
    for p in range(n_parts):
        if arow[p] >= 0:
            act[arow[p]] = p
            rowscale[arow[p]] = 1.0 / nrm[p]
    # the matrix is returned as coordinate lists (rows, cols, vals); cap is an upper bound of the number of entries
    cap = 2 * nf + 4 * m + 16 * np.sum(pd < CONTACT * h) + 4 * ne + na
    rows = np.empty(cap, np.int64)
    cols = np.empty(cap, np.int64)
    vals = np.empty(cap)
    q = 0
    # top-left block, sig * H: the diagonal starts at 1 / Av and each edge adds 1 / length^2 to the diagonal of both of
    # its ends and subtracts it from the entry that couples them (for x and for y)
    diag = np.zeros(nf)
    for i in range(nf):
        diag[i] = 1.0 / Av[free[i]]
    for k in range(m):
        ia, ib = idx[ua[k]], idx[ub[k]]
        w = 1.0 / max(el2[k], 1e-300)
        if ia >= 0:
            diag[ia] += w
        if ib >= 0:
            diag[ib] += w
        if ia >= 0 and ib >= 0:
            for c in range(2):
                rows[q] = 2 * ia + c
                cols[q] = 2 * ib + c
                vals[q] = -sig * w
                q += 1
                rows[q] = 2 * ib + c
                cols[q] = 2 * ia + c
                vals[q] = -sig * w
                q += 1
    for i in range(nf):
        for c in range(2):
            rows[q] = 2 * i + c
            cols[q] = 2 * i + c
            vals[q] = sig * diag[i]
            q += 1
    # the ties of the pairs that almost touch: w * |d_i - d_e|^2 for the vertex i and each end e of the segment
    for k in range(len(pp)):
        if pd[k] >= CONTACT * h:
            continue
        w = sig * (h / max(pd[k], 1e-9 * h) - 1.0 / CONTACT) / h**2  # zero at the distance CONTACT * h
        i = idx[pp[k]] if pp[k] < n else -1
        for end in (pa[k], pb[k]):
            j = idx[end] if end < n else -1
            for c in range(2):
                for v in (i, j):
                    if v >= 0:
                        rows[q] = 2 * v + c
                        cols[q] = 2 * v + c
                        vals[q] = w
                        q += 1
                if i >= 0 and j >= 0:
                    rows[q] = 2 * i + c
                    cols[q] = 2 * j + c
                    vals[q] = -w
                    q += 1
                    rows[q] = 2 * j + c
                    cols[q] = 2 * i + c
                    vals[q] = -w
                    q += 1
    # off-diagonal blocks: the scaled Jacobian J (rows after the 2 * nf unknowns) and its transpose
    o = 2 * nf
    for k in range(ne):
        v = ei[k]
        r = arow[ep[k]]
        if idx[v] < 0 or r < 0:
            continue
        s = rowscale[r]
        for c in range(2):
            val = s * (jx[k] if c == 0 else jy[k])
            rows[q] = o + r
            cols[q] = 2 * idx[v] + c
            vals[q] = val
            q += 1
            rows[q] = 2 * idx[v] + c
            cols[q] = o + r
            vals[q] = val
            q += 1
    # bottom-right block: a tiny negative diagonal keeps the system solvable if two constraints are dependent
    for r in range(na):
        rows[q] = o + r
        cols[q] = o + r
        vals[q] = -1e-12
        q += 1
    return rows[:q], cols[:q], vals[:q], o + na, free, act, rowscale


@njit(cache=True)
def lu_solve(Lp, Li, Lx, Up, Ui, Ux, perm_r, perm_c, b):
    """Solve A x = b from the SuperLU factors Pr A Pc = L U in CSC form (L has a unit diagonal). SuperLU's own
    triangular solve is several times slower on these matrices."""
    # Pr A Pc = L U, so x = Pc (U^-1 (L^-1 (Pr b))): permute the right side, solve with L and U, permute back.
    n = len(b)
    y = np.empty(n)
    for i in range(n):
        y[perm_r[i]] = b[i]
    for j in range(n):  # L y = y, forward, column oriented
        yj = y[j]
        if yj != 0.0:
            for k in range(Lp[j], Lp[j + 1]):
                i = Li[k]
                if i > j:
                    y[i] -= Lx[k] * yj
    for j in range(n - 1, -1, -1):  # U z = y, backward, column oriented
        d = 0.0
        for k in range(Up[j], Up[j + 1]):
            if Ui[k] == j:
                d = Ux[k]
                break
        y[j] /= d
        yj = y[j]
        if yj != 0.0:
            for k in range(Up[j], Up[j + 1]):
                i = Ui[k]
                if i < j:
                    y[i] -= Ux[k] * yj
    x = np.empty(n)
    for i in range(n):
        x[i] = y[perm_c[i]]
    return x
