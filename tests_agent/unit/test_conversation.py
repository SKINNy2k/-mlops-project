from agent.conversation import ConversationStore, Turn


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def turn(text: str) -> Turn:
    return Turn(user_message=text, messages=[{"role": "user", "content": text},
                                             {"role": "tool", "content": "123"},
                                             {"role": "assistant", "content": "ok"}])


def test_new_conversation_gets_an_id():
    conversation = ConversationStore().get_or_create(None)
    assert len(conversation.id) == 32 and conversation.turns == []


def test_history_and_user_texts():
    store = ConversationStore()
    conversation = store.get_or_create("abc")
    store.save_turn(conversation, turn("first"))
    store.save_turn(conversation, turn("second"))
    loaded = store.get_or_create("abc")
    assert loaded.user_texts() == ["first", "second"]  # tool and assistant text excluded
    assert len(loaded.history()) == 6


def test_keeps_only_recent_turns():
    store = ConversationStore(max_turns=2)
    conversation = store.get_or_create("abc")
    for text in ["1", "2", "3"]:
        store.save_turn(conversation, turn(text))
    assert store.get_or_create("abc").user_texts() == ["2", "3"]


def test_expired_conversations_are_forgotten():
    clock = Clock()
    store = ConversationStore(ttl_seconds=10, clock=clock)
    store.save_turn(store.get_or_create("abc"), turn("hello"))
    clock.now = 11
    assert store.get_or_create("abc").turns == []


def test_least_recently_used_conversation_is_evicted():
    store = ConversationStore(max_conversations=2)
    for cid in ["a", "b"]:
        store.save_turn(store.get_or_create(cid), turn(cid))
    store.get_or_create("a")  # touch a
    store.save_turn(store.get_or_create("c"), turn("c"))
    assert len(store) == 2
    assert store.get_or_create("b").turns == [] and store.get_or_create("a").user_texts() == ["a"]


def test_has_prediction_tracks_turns_with_a_real_prediction():
    store = ConversationStore()
    conversation = store.get_or_create("abc")
    store.save_turn(conversation, turn("hello"))
    assert not store.get_or_create("abc").has_prediction()
    store.save_turn(conversation, Turn("5.1, 3.5, 1.4, 0.2", [], made_prediction=True))
    assert store.get_or_create("abc").has_prediction()
