use std::collections::HashMap;

use tsclientlib::events::Event;
use tsclientlib::{ChannelId, ClientId, MessageTarget};

use crate::state::ChannelClientInfo;

/// Snapshot of a client currently visible on the TS3 server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackedClient {
    pub id: ClientId,
    pub nickname: String,
    pub channel_id: ChannelId,
}

#[derive(Debug, Clone)]
pub struct IncomingTextMessage {
    pub target: MessageTarget,
    pub invoker_id: ClientId,
    pub invoker_name: String,
    pub message: String,
}

#[derive(Debug, Default)]
pub struct TrackedBookUpdates {
    pub messages: Vec<IncomingTextMessage>,
    pub left_clients: Vec<u16>,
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

    /// Synchronize tracked clients from `tsclientlib` bookkeeping state and return departed IDs.
    pub fn sync_from_book(
        &mut self,
        state: &tsclientlib::data::Connection,
        log_changes: bool,
    ) -> Vec<u16> {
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

        let mut left_clients = Vec::new();
        for (&id, prev) in &self.clients {
            if !next.contains_key(&id) {
                left_clients.push(id.0);
                if log_changes {
                    tracing::info!(
                        client_id = id.0,
                        nickname = %prev.nickname,
                        "client left view"
                    );
                }
            }
        }

        self.clients = next;
        left_clients
    }

    /// Process incoming book events (such as text messages) and refresh client state.
    pub fn handle_book_events(
        &mut self,
        events: &[Event],
        state: &tsclientlib::data::Connection,
        log_changes: bool,
    ) -> TrackedBookUpdates {
        let mut messages = Vec::new();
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
                messages.push(IncomingTextMessage {
                    target: *target,
                    invoker_id: invoker.id,
                    invoker_name: invoker.name.clone(),
                    message: message.clone(),
                });
            }
        }

        let left_clients = self.sync_from_book(state, log_changes);
        TrackedBookUpdates {
            messages,
            left_clients,
        }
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

    /// Sorted list of `(client_id, nickname)` for other clients currently in the bot's channel.
    pub fn own_channel_clients(&self) -> Vec<ChannelClientInfo> {
        let Some(own_channel) = self.own_channel else {
            return Vec::new();
        };

        let mut list: Vec<ChannelClientInfo> = self
            .clients
            .values()
            .filter(|c| Some(c.id) != self.own_client && c.channel_id == own_channel)
            .map(|c| ChannelClientInfo {
                client_id: c.id.0,
                nickname: c.nickname.clone(),
            })
            .collect();
        list.sort_by(|a, b| a.nickname.cmp(&b.nickname));
        list
    }
}
