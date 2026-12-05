"""Runtime request order, independent from capture-time bank branches."""
class SessionCursor:
    def __init__(self):
        self.session = None
        self.next_chunk = 5
        self.ordinal = None
        self.closed = False

    def bind(self, session):
        if self.closed or self.session is not None:
            raise RuntimeError('cache slot already leased or closed')
        self.session, self.next_chunk, self.ordinal = session, 5, None

    def begin(self, session, chunk):
        if self.closed or self.session != session or chunk != self.next_chunk or self.ordinal is not None:
            raise RuntimeError('stale/reordered cache request')
        self.ordinal = 0

    def take(self, refresh=False):
        if self.ordinal is None or self.ordinal >= 5 or bool(refresh) != (self.ordinal == 4):
            raise RuntimeError('four denoises then one refresh required')
        mode = 'fill' if self.ordinal == 0 else 'reuse'
        self.ordinal += 1
        return mode

    def commit(self):
        if self.ordinal != 5:
            raise RuntimeError('incomplete chunk cannot publish')
        self.next_chunk += 1
        self.ordinal = None

    def park(self, session):
        if self.session != session or self.ordinal is not None:
            raise RuntimeError('incomplete/stale session cannot park')
        self.session = None

    def close(self):
        if self.ordinal is not None:
            raise RuntimeError('inflight cache lease')
        self.closed, self.session = True, None
