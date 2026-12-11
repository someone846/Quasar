#!/usr/bin/env python3
"""Evaluate the strict-radius Quasar IOP bound for one parameter record.

Input is JSON containing L, d_QA, h_QA, rfc_layers (a list of M, d, h
objects), A (stage names mapped to integer field-error numerators), and
setup_failure (a probability upper bound as a fraction or decimal string).
Use null setup_failure for a claim conditional on good setup. Supply t and q,
or set A_independent_of_queries to true to select them with fixed A. When A
depends on the query counts, supply its values at the given t and q.

This calculates bounds for the supplied hypotheses. It does not certify
distance lower bounds, manuscript formulas, or an implementation transcript.
"""

import argparse
import csv
import json
from decimal import Decimal, ROUND_CEILING, getcontext, localcontext
from fractions import Fraction
from math import comb
from pathlib import Path


FIELD = 2**127 - 1
TARGET = Fraction(1, 2**100)
ROOT = Path(__file__).resolve().parents[1]


def miss_probability(length, distance, radius):
    if not all(type(x) is int for x in (length, distance, radius)):
        raise ValueError("length, distance and radius must be integers")
    if not 0 <= 3 * radius < distance <= length:
        raise ValueError("require 0 <= 3h < d <= length")
    return Fraction(length - radius - 1, length)


def qa_error(length, radius, queries):
    if type(queries) is not int or not 1 <= queries <= length:
        raise ValueError("QA query count must be in [1, L]")
    return Fraction(comb(length - radius - 1, queries), comb(length, queries))


def first_count(predicate, limit=None):
    """Find the first positive index satisfying a monotone predicate."""
    lo, hi = 0, 1
    while not predicate(hi):
        lo = hi
        hi = 2 * hi if limit is None else min(limit, 2 * hi)
        if hi == lo:
            raise ValueError("query budget is infeasible within the domain")
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    return hi


def probability(value):
    with localcontext() as ctx:
        ctx.prec = 80
        return Decimal(value.numerator) / Decimal(value.denominator)


def bits(value):
    if not value:
        return None
    with localcontext() as ctx:
        ctx.prec = 70
        return str(-probability(value).ln() / Decimal(2).ln())


def evaluate(record):
    length, radius = record["L"], record["h_QA"]
    miss_probability(length, record["d_QA"], radius)
    beta = max(miss_probability(layer["M"], layer["d"], layer["h"])
               for layer in record["rfc_layers"])
    terms = record["A"]
    if not terms or any(type(x) is not int or x < 0 for x in terms.values()):
        raise ValueError("A requires nonnegative integer counts by stage")
    field_errors = {stage: Fraction(count, FIELD) for stage, count in terms.items()}
    setup = record["setup_failure"]
    if setup is not None and not isinstance(setup, str):
        raise ValueError("use an exact string for the setup upper bound")
    setup = Fraction(setup) if setup is not None else None
    if setup is not None and not 0 <= setup <= 1:
        raise ValueError("setup upper bound is outside [0, 1]")
    field_error = sum(field_errors.values())
    fixed_error = field_error + (setup or 0)
    remaining = TARGET - fixed_error
    output = {
        "scope": "conditional_on_good_setup" if setup is None else "including_setup_failure",
        "field_order": FIELD,
        "target_bits": 100,
        "A": sum(terms.values()),
        "A_by_stage": terms,
        "field_error_by_stage": {stage: str(probability(err)) for stage, err in field_errors.items()},
        "beta": str(beta),
        "setup_error": str(probability(setup)) if setup is not None else None,
        "fixed_error": str(probability(fixed_error)),
        "fixed_error_bits": bits(fixed_error),
        "remaining_budget": str(probability(remaining)),
    }

    if remaining <= 0:
        fixed_terms = field_errors | {"setup": setup or 0}
        return output | {"status": "no_positive_query_budget", "t": None, "q": None,
                         "dominant_fixed_term": max(fixed_terms, key=fixed_terms.get)}

    t, q = record.get("t"), record.get("q")
    if t is None and q is None and record.get("A_independent_of_queries") is True:
        t = first_count(lambda count: qa_error(length, radius, count) <= remaining / 2, length)
        q = first_count(lambda count: beta**count <= remaining - qa_error(length, radius, t))
    if type(q) is not int or q < 1:
        raise ValueError("supply positive t and q, or declare that A is query-independent")
    sampling, paths = qa_error(length, radius, t), beta**q
    conditional = sampling + paths + field_error
    total = conditional + (setup or 0)
    return output | {
        "status": "bound_within_target" if total <= TARGET else "bound_exceeds_target",
        "t": t, "q": q,
        "qa_column_error": str(probability(sampling)),
        "final_path_error": str(probability(paths)),
        "conditional_iop_error": str(probability(conditional)),
        "conditional_iop_bits": bits(conditional),
        "total_error": str(probability(total)),
        "bound_bits": bits(total),
    }


def rfc_distances(n2):
    """Rate-half repetition bottom with independent uniform nonzero diagonals."""
    layers = [dict(M=2, d=2, h=0, failure_power=None)]
    n, zeros = 2, 0
    for _ in range(n2):
        # BaseFold's per-stage zero-count bound. For this range of T,
        # (FIELD-1)**(T+1) >= 2**(127*(T+1)-1) by Bernoulli.
        numerator_power = 2*n + 254*(zeros+1) + 1
        threshold = max(2*zeros+1, (numerator_power+110+126)//127 - 1)
        if threshold-1 < n+zeros:
            zeros = threshold-1
            failure_power = 127*(threshold+1) - numerator_power
            assert failure_power >= 110 and threshold+1 <= 2**125
        else:
            zeros += n
            failure_power = None
        n *= 2
        distance = n-zeros
        layers.append(dict(M=n, d=distance, h=(distance-1)//3, failure_power=failure_power))
    return layers[::-1]


def qa_log2(value):
    return Decimal(value).ln() / Decimal(2).ln()


def qa_failure(q, row_log, delta):
    power = qa_log2(q)
    entropy = -delta*qa_log2(delta) - (1-delta)*qa_log2(1-delta)
    margin = power - delta*qa_log2(q-1) - entropy - (power+row_log)/2
    if margin <= 0:
        return Decimal(1)
    ratio = Decimal(2) ** (-2*margin)
    lo = int((1/(2*delta)).to_integral_value(rounding=ROUND_CEILING))
    failures = Decimal(2**row_log)/q**2 + ratio**lo / ((1-ratio)*(q-1))
    # Systematic generation is the original distribution conditioned on the
    # first generator being a unit in the split group algebra (Theorem 4.4).
    return failures/(1-Decimal(1)/q)**(2**row_log)


def qa_distance(q, r, target):
    lo, hi = Decimal(0), Decimal("0.5")
    if Decimal(2**r)/q**2 >= Decimal(2) ** -target:
        return None
    for _ in range(75):
        mid = (lo+hi)/2
        if qa_failure(q, r, mid) <= Decimal(2) ** -target:
            lo = mid
        else:
            hi = mid
    return lo


def main_record(log_n):
    getcontext().prec = 90

    n1, n2, c = 8, log_n-8, 2
    length = c << n2
    claims = 10  # Four selector, two parity, two systematic, one index, one evaluation.
    k = (claims-1).bit_length()
    selector_rounds = (length-1).bit_length()
    d_qa = int(length*qa_distance(FIELD, n2, 103))
    h_qa = (d_qa-1)//3
    assert qa_failure(FIELD, n2, Decimal(d_qa)/length) < Decimal(2)**-104
    qa_setup = Fraction(1, 2**103)
    layers = rfc_distances(n2)
    rfc_setup = sum((Fraction(1, 2**layer["failure_power"]) for layer in layers
                     if layer["failure_power"] is not None), Fraction())
    setup = qa_setup + rfc_setup
    h0 = layers[0]["h"]
    terms = {
        "row_challenge": h_qa+1,
        "selector_challenge": 0,
        "selector_sumcheck": 2*selector_rounds,
        "joint_block_challenge": n2+c-2,
        "outer_wht": 3*n2,
        "inner_wht": 2*n2,
        "batch_weights": k*(h0+2),
        "batch_sumcheck": n2*(h0+3),
        "folding": sum(layer["h"]+3 for layer in layers[1:]),
    }
    available = TARGET - setup - Fraction(sum(terms.values()), FIELD)
    record = dict(log2_N=log_n, N=1 << log_n, N1=1 << n1, N2=1 << n2, c=c, L=length,
                  J=claims, k=k, field_order=FIELD, qa_code_rate="1/2", rfc_code_rate="1/2",
                  folding_depth=n2, terminal_message_log=0, d_QA=d_qa, h_QA=h_qa,
                  rfc_layers=layers, qa_setup_error=str(qa_setup), rfc_setup_error=str(rfc_setup),
                  setup_failure=str(setup), A=terms)
    if available <= 0:
        return record | evaluate(record)
    # Use half of the remaining budget for QA, then charge the actual t-1
    # selector term before finding the smallest path-query count for that t.
    t = first_count(lambda count: qa_error(length, h_qa, count) <= available/2, length)
    terms["selector_challenge"] = t-1
    path_budget = available - qa_error(length, h_qa, t) - Fraction(t-1, FIELD)
    if path_budget <= 0:
        return record | {"status": "selected_t_exhausts_path_budget", "t": t, "q": None}
    beta = max(Fraction(layer["M"]-layer["h"]-1, layer["M"]) for layer in layers)
    q = first_count(lambda count: beta**count <= path_budget)
    record.update(t=t, q=q)
    result = evaluate(record)
    assert result["status"] == "bound_within_target"
    return record | result | {"rom_bits": None}


def write_ledger(sizes=(22, 24, 26, 28), prefix="quasar_d3"):
    rows = [main_record(k) for k in sizes]
    directory = ROOT/"security"
    (directory/f"{prefix}_parameters.json").write_text(json.dumps(rows, indent=2)+"\n")
    columns = ("log2_N", "N", "N1", "N2", "c", "L", "J", "k", "field_order", "qa_code_rate",
               "rfc_code_rate", "folding_depth", "terminal_message_log", "d_QA", "h_QA", "t", "q", "beta",
               "qa_setup_error", "rfc_setup_error", "setup_error", "A", "qa_column_error", "batch_error",
               "folding_error", "final_path_error", "conditional_iop_bits", "bound_bits", "rom_bits", "status")
    with (directory/f"{prefix}_parameters.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        for record in rows:
            terms = record["A_by_stage"]
            record["batch_error"] = str(probability(Fraction(terms["batch_weights"]+terms["batch_sumcheck"], FIELD)))
            record["folding_error"] = record["field_error_by_stage"]["folding"]
            writer.writerow({column: record.get(column) for column in columns})
    with (directory/f"{prefix}_rfc_layers.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, ("log2_N", "i", "M", "d", "h", "failure_power"))
        writer.writeheader()
        for record in rows:
            for i, layer in enumerate(record["rfc_layers"]):
                writer.writerow(dict(log2_N=record["log2_N"], i=i, **layer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path, nargs="?")
    parser.add_argument("--main-table", action="store_true")
    parser.add_argument("--gpu-table", action="store_true")
    args = parser.parse_args()
    if args.main_table:
        write_ledger()
        return
    if args.gpu_table:
        write_ledger((20, 22, 24, 26, 28, 30), "quasar_d3_gpu")
        return
    if args.parameters is None:
        parser.error("provide a parameter file or pass --main-table")
    result = evaluate(json.loads(args.parameters.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
