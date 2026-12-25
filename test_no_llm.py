"""Checks that the tool works with no LLM: no key, or a key that is rejected.

Uses the real roster and play-type CSVs. Run: python test_no_llm.py
"""
import os
import sys

import pandas as pd
import requests

import query_router
from compute_offense import find_player_in_text

failures = 0


def check(label, condition):
    global failures
    print(f"  {'ok' if condition else 'FAIL'}: {label}")
    failures += not condition


df = pd.read_csv("data/hustle_stats_2025_26.csv")
prior_df = pd.read_csv("data/hustle_stats_2024_25.csv")


def ask(question):
    return query_router.route(question, df, prior_df=prior_df)


def rejected(*args, **kwargs):
    response = requests.Response()
    response.status_code = 401
    response.url = "https://api.groq.com/openai/v1/chat/completions"
    return response


real_post = requests.post
for setup in ("no key", "rejected key"):
    print(f"\n[{setup}]")
    if setup == "no key":
        os.environ.pop("GROQ_API_KEY", None)
    else:
        os.environ["GROQ_API_KEY"] = "bad"
        query_router.requests.post = rejected

    for question, player in [
        ("What's Stephen Curry's signature play type?", "Stephen Curry"),
        ("What does Nikola Jokic do best offensively?", "Nikola Jokić"),
        ("what is Jalen Brunson's signature play type", "Jalen Brunson"),
        ("what's steph curry's go-to move", "Stephen Curry"),
    ]:
        r = ask(question)
        check(f"{question} -> {player}",
              r["method"] == "deterministic"
              and r["function_matched"] == "signature_play_type"
              and r["resolved_player_name"] == player and r["table"])

    for question, expected in [
        ("What's Curry's signature play type?", "needs_clarification"),
        ("What's his signature play type?", "needs_clarification"),
        ("Is this player trending up or down defensively?", "needs_clarification"),
        ("How much is Victor Wembanyama worth in a trade?", "out_of_scope"),
        ("Who is the best scorer in the league?", "out_of_scope"),
    ]:
        r = ask(question)
        check(f"{question} -> {expected}", r["function_matched"] == expected)
        check("  no internal error shown",
              not any(w in r["answer"].lower() for w in ("error", "http", "groq", "401")))
query_router.requests.post = real_post

print("\n[every roster name resolves to itself]")
names = pd.read_csv("data/hustle_stats_2025_26.csv")["PLAYER_NAME"].unique()
wrong = []
for name in names:
    try:
        found = find_player_in_text(f"What is {name}'s signature play type?")
    except ValueError as e:
        found = str(e)
    if found != name:
        wrong.append((name, found))
check(f"{len(names)} names, {len(wrong)} wrong {wrong[:5]}", not wrong)

print("\nAll checks passed." if not failures else f"\n{failures} check(s) FAILED")
sys.exit(bool(failures))
