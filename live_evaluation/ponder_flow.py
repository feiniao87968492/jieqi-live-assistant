"""UI-thread coordination of optional opponent-turn work."""


class PrecomputeWorkflow:
    def _cancel_precompute(self, reason, *, clear=True):
        service = getattr(self, '_precomputer', None)
        if service is not None:
            service.stop(reason, clear=clear, release=clear)

    def _drain_precompute(self):
        service = getattr(self, '_precomputer', None)
        if service is None:
            return
        for event in service.drain_events():
            generation = event.pop('generation', None)
            if (generation == self._generation and self.recorder is not None
                    and self._session_is_active()):
                self.recorder.append('precomputation', event)

    def _update_precompute(self):
        service = getattr(self, '_precomputer', None)
        if service is None:
            return
        controller, adapter = self.controller, self.adapter
        enabled = getattr(self, 'precompute_var', None)
        if (not enabled or not enabled.get() or self._closing or not self.monitoring
                or not self.loop_var.get() or not controller or not adapter
                or not self.initial_verified or getattr(self, '_snapshot', None) is not None
                or getattr(self, '_finish_pending', False)
                or controller.requires_reconciliation
                or controller.phase in {'paused', 'finished'}):
            service.stop('inactive_or_disabled', clear=True, release=True)
            return
        if controller.phase == 'awaiting_confirmation':
            service.stop('awaiting_confirmation', clear=True)
            return
        context = (self._generation, controller, adapter)
        if context != getattr(self, '_precompute_context', None):
            service.stop('session_context_changed', clear=True, release=True)
            self._precompute_context = context
        if controller.phase != 'waiting_opponent':
            service.stop('our_turn', clear=False)
            return
        observation = getattr(self, '_observation', None)
        if (not observation or not observation.complete
                or observation.board != controller.position.board
                or getattr(self, '_stable_count', 0) < 2
                or self._jobs.intersection({'confirm', 'correct', 'initial_check', 'assist_sync',
                    'snapshot_sync', 'analysis', 'analysis_transition', 'finish', 'hint', 'execute'})):
            service.stop('waiting_for_confirmed_frame', clear=False)
            return
        service.start(controller.position, adapter.spec, self.project_root,
                      adapter.frozen_fingerprint['fingerprint'], generation=self._generation)

    def _take_precomputed(self, position):
        service = getattr(self, '_precomputer', None)
        enabled = getattr(self, 'precompute_var', None)
        if service is None or not enabled or not enabled.get():
            return None
        return service.take(position, self.adapter.frozen_fingerprint['fingerprint'],
                            self.adapter.spec.budget_ms)
