use std::collections::HashMap;

use tsclientlib::events::Event;
use tsclientlib::{ChannelId, ClientId};

/// Snapshot of a client currently visible on the TS3 server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackedClient {
    pub id: ClientId,
    pub nickname: String,
    pub channel_id: ChannelId,
}

/// Tracks `ClientId -> TrackedClient` and current channel membership.
#[derive(Debug, Default)]
pub struct ClientTracker {
    clients: HashMap<ClientId, TrackedClient>,
    own_client: Option<ClientId>,
    own_channel: Option<ChannelId>,
}

impl ClientTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.clients.clear();
        self.own_client = None;
        self.own_channel = None;
    }

    /// Synchronize tracked clients from `tsclientlib` bookkeeping state and log changes.
    pub fn sync_from_book(&mut self, state: &tsclientlib::data::Connection, log_changes: bool) {
        self.own_client = Some(state.own_client);
        self.own_channel = state.clients.get(&state.own_client).map(|c| c.channel);

        let mut next: HashMap<ClientId, TrackedClient> =
            HashMap::with_capacity(state.clients.len());
        for (&id, client) in &state.clients {
            let entry = TrackedClient {
                id,
                nickname: client.name.clone(),
                channel_id: client.channel,
            };

            if log_changes {
                match self.clients.get(&id) {
                    None => {
                        tracing::info!(
                            client_id = id.0,
                            nickname = %entry.nickname,
                            channel_id = entry.channel_id.0,
                            "client entered view"
                        );
                    }
                    Some(prev) => {
                        if prev.nickname != entry.nickname {
                            tracing::info!(
                                client_id = id.0,
                                old_nickname = %prev.nickname,
                                new_nickname = %entry.nickname,
                                "client renamed"
                            );
                        }
                        if prev.channel_id != entry.channel_id {
                            tracing::info!(
                                client_id = id.0,
                                nickname = %entry.nickname,
                                old_channel_id = prev.channel_id.0,
                                new_channel_id = entry.channel_id.0,
                                "client switched channel"
                            );
                        }
                    }
                }
            }

            next.insert(id, entry);
        }

        if log_changes {
            for (&id, prev) in &self.clients {
                if !next.contains_key(&id) {
                    tracing::info!(
                        client_id = id.0,
                        nickname = %prev.nickname,
                        "client left view"
                    );
                }
            }
        }

        self.clients = next;
    }

    /// Process incoming book events (such as text messages) and refresh client state.
    pub fn handle_book_events(
        &mut self,
        events: &[Event],
        state: &tsclientlib::data::Connection,
        log_changes: bool,
    ) {
        for event in events {
            if let Event::Message {
                target,
                invoker,
                message,
            } = event
            {
                tracing::info!(
                    ?target,
                    invoker_id = invoker.id.0,
                    invoker_name = %invoker.name,
                    message = %message,
                    "received TS3 message"
                );
            }
        }

        self.sync_from_book(state, log_changes);
    }

    pub fn own_client_id(&self) -> Option<ClientId> {
        self.own_client
    }

    pub fn own_channel_name(&self, state: &tsclientlib::data::Connection) -> String {
        self.own_channel
            .and_then(|cid| state.channels.get(&cid))
            .map(|ch| ch.name.clone())
            .unwrap_or_else(|| "unknown".to_string())
    }

    pub fn nickname(&self, id: ClientId) -> String {
        self.clients
            .get(&id)
            .map(|c| c.nickname.clone())
            .unwrap_or_else(|| format!("Client({})", id.0))
    }

    /// Sorted list of other clients currently in the bot's channel.
    pub fn own_channel_members(&self) -> Vec<String> {
        let Some(own_channel) = self.own_channel else {
            return Vec::new();
        };

        let mut names: Vec<String> = self
            .clients
            .values()
            .filter(|c| Some(c.id) != self.own_client && c.channel_id == own_channel)
            .map(|c| c.nickname.clone())
            .collect();
        names.sort();
        names
    }
}
