import test from 'node:test';
import assert from 'node:assert/strict';

const store = new Map();
globalThis.localStorage = {
    getItem: key => (store.has(key) ? store.get(key) : null),
    setItem: (key, val) => store.set(key, String(val)),
    removeItem: key => store.delete(key),
};

const {
    loadChatSessions,
    createSession,
    saveSession,
    deleteSession,
    clearAllHistory,
    generateTitle,
} = await import('./chatHistory.js');

test('recovers safely from corrupted or non-array localStorage JSON', () => {
    store.clear();
    store.set('localrag_chat_history', '{"bad":"shape"}');
    assert.deepEqual(loadChatSessions(), []);

    store.set('localrag_chat_history', '{not-valid-json');
    assert.deepEqual(loadChatSessions(), []);
});

test('persists sessions across refresh, supports switching updates, and deletes cleanly', () => {
    store.clear();
    const s1 = createSession();
    const s2 = createSession();
    assert.notEqual(s1.id, s2.id);

    const msgs1 = [{ role: 'user', content: 'What is retrieval augmented generation in detail?' }];
    saveSession(s1.id, msgs1, generateTitle(msgs1[0]));
    saveSession(s2.id, [{ role: 'user', content: 'Second session' }], 'Second session');

    const refreshed = loadChatSessions();
    assert.equal(refreshed.length, 2);
    assert.equal(refreshed[0].title.endsWith('...'), true);

    saveSession(s1.id, [...msgs1, { role: 'assistant', content: 'Error: Request failed', success: false }], generateTitle(msgs1[0]));
    const updated = loadChatSessions().find(s => s.id === s1.id);
    assert.equal(updated.messages.length, 2);

    deleteSession(s2.id);
    assert.equal(loadChatSessions().length, 1);

    clearAllHistory();
    assert.deepEqual(loadChatSessions(), []);
});
