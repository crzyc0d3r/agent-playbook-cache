import pytest

from playbookcache import (
    DEFAULT_SCRIPT,
    OrderStore,
    PlainAgent,
    PlaybookAgent,
    SemanticCacheAgent,
    SimulatedLLM,
    Tools,
    run,
)
from playbookcache.cli import main
from playbookcache.embeddings import cosine, embed, extract_order_id, tokens
from playbookcache.scenario import judge

Q1 = "What's the status of my refund for order 1001?"
Q2 = "Has my refund for order 1001 gone through yet?"


def fresh(agent_cls, **kw):
    store = OrderStore.demo()
    return agent_cls(SimulatedLLM(latency=1.0), Tools(store), **kw), store


def test_paraphrases_embed_close_and_unrelated_far():
    assert cosine(embed(Q1), embed(Q2)) >= 0.6
    assert cosine(embed(Q1), embed("Please cancel order 1002 and ship a replacement keyboard")) < 0.6
    assert extract_order_id(Q2) == "1001"
    assert "1001" not in tokens(Q2)


def test_plain_agent_is_always_current_and_always_two_calls():
    agent, store = fresh(PlainAgent)
    t1 = agent.handle(Q1)
    store.set_refund_status("1001", "refunded")
    t2 = agent.handle(Q2)
    assert (t1.llm_calls, t2.llm_calls) == (2, 2)
    assert "processing" in t1.reply and "refunded" in t2.reply
    assert t1.tool_calls == ["lookup_order", "get_refund_status"]


def test_semantic_cache_hits_fast_but_serves_stale_state():
    agent, store = fresh(SemanticCacheAgent)
    t1 = agent.handle(Q1)
    store.set_refund_status("1001", "refunded")
    t2 = agent.handle(Q2)
    assert t1.cache == "miss" and t1.llm_calls == 2
    assert t2.cache == "hit" and t2.llm_calls == 0 and t2.tool_calls == []
    assert t2.seconds < t1.seconds
    assert "processing" in t2.reply and "refunded" not in t2.reply  # the stale answer


def test_playbook_agent_reuses_steps_not_answers():
    agent, store = fresh(PlaybookAgent)
    t1 = agent.handle(Q1)
    store.set_refund_status("1001", "refunded")
    t2 = agent.handle(Q2)
    assert t1.cache == "miss" and t1.llm_calls == 2
    assert t2.cache == "hit" and t2.llm_calls == 1  # planning skipped, answer rendered
    assert t2.tool_calls == ["lookup_order", "get_refund_status"]  # live data fetched again
    assert "refunded" in t2.reply
    assert agent.playbooks[0].uses == 1


def test_playbook_rebinds_entities_to_the_new_question():
    agent, _ = fresh(PlaybookAgent)
    agent.handle("What's the status of my refund for order 1001?")
    t = agent.handle("Where is my refund for order 2001?")
    assert t.cache == "hit"
    assert "2001" in t.reply and "refunded" in t.reply


def test_unrelated_question_misses_both_caches():
    sc, _ = fresh(SemanticCacheAgent)
    pb, _ = fresh(PlaybookAgent)
    sc.handle(Q1)
    pb.handle(Q1)
    assert sc.handle("Tell me about order 1002").cache == "miss"
    assert pb.handle("Tell me about order 1002").cache == "miss"


def test_unknown_order_is_handled():
    agent, _ = fresh(PlainAgent)
    t = agent.handle("What's the status of my refund for order 9999?")
    assert "couldn't find" in t.reply


def test_scenario_matches_the_three_way_story():
    results = {r.agent: r for r in run(latency=4.5)}
    plain, cache, play = results["plain agent"], results["semantic cache"], results["playbook agent"]
    assert plain.correct == [True, True] and plain.total_calls == 4
    assert cache.correct == [True, False] and cache.turns[1].llm_calls == 0
    assert play.correct == [True, True] and play.total_calls == 3
    assert play.turns[1].seconds < plain.turns[1].seconds
    assert judge("Your refund is refunded.", "refunded")


def test_cli_text_and_json(capsys):
    assert main(["--latency", "1"]) == 0
    text = capsys.readouterr().out
    assert "Totals" in text and "semantic cache" in text
    assert main(["--json"]) == 0
    import json

    data = json.loads(capsys.readouterr().out)
    assert [d["agent"] for d in data] == ["plain agent", "semantic cache", "playbook agent"]
    assert len(DEFAULT_SCRIPT) == 2


def test_openai_adapter_requires_key(monkeypatch):
    from playbookcache.llm import OpenAIChatLLM

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAIChatLLM()


def test_semantic_cache_is_scoped_to_the_current_order():
    agent, _ = fresh(SemanticCacheAgent)
    agent.handle(Q1)
    turn = agent.handle("What's the status of my refund for order 2001?")
    assert turn.cache == "miss"
    assert "2001" in turn.reply and "refunded" in turn.reply
    assert "1001" not in turn.reply


def test_missing_entity_cannot_replay_another_orders_plan():
    agent, _ = fresh(PlaybookAgent)
    agent.handle(Q1)
    turn = agent.handle("What's the status of my refund?")
    assert turn.cache == "miss" and turn.tool_calls == []
    assert "1001" not in turn.reply
    assert len(agent.playbooks) == 1 and agent.playbooks[0].uses == 0
    with pytest.raises(ValueError, match="order id"):
        agent._bind(agent.playbooks[0].steps, "What about my refund?")


def test_saved_reply_template_is_used_on_a_live_cache_hit():
    agent, store = fresh(PlaybookAgent)
    agent.handle(Q1)
    agent.playbooks[0].reply_template = "Live {get_refund_status.refund_status} for {get_refund_status.order_id}."
    store.set_refund_status("1001", "refunded")
    turn = agent.handle(Q2)
    assert turn.cache == "hit" and turn.llm_calls == 1
    assert turn.reply.startswith("Live refunded for 1001.")


@pytest.mark.parametrize("latency", [-1, float("nan"), float("inf")])
def test_latency_must_be_finite_and_nonnegative(latency):
    with pytest.raises(ValueError, match="latency"):
        SimulatedLLM(latency=latency)


def test_cli_reports_invalid_latency_without_a_traceback(capsys):
    with pytest.raises(SystemExit) as result:
        main(["--latency", "nan"])
    assert result.value.code == 2
    error = capsys.readouterr().err
    assert "latency must be finite" in error and "Traceback" not in error
