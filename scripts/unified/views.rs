impl Projection {
    /// One record in the seat order used by the value loss. Only the
    /// explicitly full-hand target stream can inspect the second hand.
    pub(crate) fn training_row(&self, g: &Game, v: &Observation, full: bool) -> Result<Vec<u8>> {
        let hero = v.viewer.index();
        let mut input = [[0f32; WIDTH + 8]; 2];
        if full {
            let pair = self.pair(g, v);
            for seat in 0..2 {
                input[seat][..WIDTH].copy_from_slice(&pair[seat ^ hero]);
            }
        } else {
            input = self.ppo_input(v)?;
        }
        let mut groups: [Vec<u16>; 6] = Default::default();
        let mut put = |seat: usize, zone: usize, card: Card| {
            let id = self.card_ids[card.index()];
            if id != 0 {
                groups[3 * (seat ^ hero) + zone].push(id);
            }
        };
        for o in &v.objects {
            if o.zone == Zone::Battlefield
                && !v
                    .face_down_permanents
                    .iter()
                    .any(|p| p.object == o.reference)
            {
                put(o.controller.index(), 0, o.card);
            }
            if o.zone == Zone::Hand
                && (o.owner == v.viewer || (!full && v.known_hand.contains(&o.reference)))
            {
                put(o.owner.index(), 2, o.card);
            }
        }
        for item in &v.stack {
            if let Some((id, c)) = item.source_identity()
                && !v.face_down_spells.iter().any(|p| p.object == id)
            {
                put(item.controller.index(), 1, c);
            }
        }
        if full {
            let other = g.observe(v.viewer.other());
            for o in &other.objects {
                if o.owner == other.viewer && o.zone == Zone::Hand {
                    put(other.viewer.index(), 2, o.card);
                }
            }
        }
        let mut bytes = Vec::with_capacity(1300);
        bytes.extend((hero as u32).to_le_bytes());
        bytes.extend(u32::from(full).to_le_bytes());
        bytes.extend((v.revision as u64).to_le_bytes());
        // Omit all 3 x 16 card channels, as their values change after
        // every optimizer step. Only static properties are stored.
        for row in &input {
            for range in [0..88, 104..128, 144..168, 184..192] {
                for &value in &row[range] {
                    bytes.extend(value.to_le_bytes());
                }
            }
        }
        for group in &groups {
            bytes.extend(
                u16::try_from(group.len())
                    .map_err(|_| "too many cards")?
                    .to_le_bytes(),
            );
        }
        for group in groups {
            for id in group {
                bytes.extend(id.to_le_bytes());
            }
        }
        Ok(bytes)
    }
}
