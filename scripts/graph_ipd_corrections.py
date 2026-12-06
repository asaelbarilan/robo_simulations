"""Explicit, opt-in corrections to pinned upstream code loaded in memory only."""
import inspect,textwrap,difflib,hashlib,json,importlib

def install(runner,fix_loss,fix_order,out):
    records=[]
    def record(name,before,after):
        assert before!=after
        (out/(name+'.patch')).write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='original/'+name,tofile='corrected/'+name)))
        records.append(dict(name=name,original_sha256=hashlib.sha256(before.encode()).hexdigest(),modified_sha256=hashlib.sha256(after.encode()).hexdigest()))
    if fix_loss:
        cls=runner.RayDQNAgent.__ray_metadata__.modified_class
        before=textwrap.dedent(inspect.getsource(cls.step_train))
        target='oldq = self(states).gather(1, actions)'
        assert before.count(target)==1
        after=before.replace(target,target+'.squeeze(-1)')
        marker='        loss = torch.mean((newq - oldq) ** 2)'
        assert after.count(marker)==1
        after=after.replace(marker,'        assert newq.shape == oldq.shape\n        self.aligned_shape_checks = getattr(self, "aligned_shape_checks", 0) + 1\n'+marker)
        namespace={};exec(compile(after,'<explicit-dqn-loss-correction>','exec'),vars(importlib.import_module("models.ray.dqn")),namespace)
        cls.step_train=namespace['step_train'];record('dqn_step_train',before,after)
    if fix_order:
        before=inspect.getsource(runner.process_train)
        old='''                population[agent_pairs[idx_agent, j]].store_buffer.remote(
                    "rewards", rewards[idx_agent, j]
                )
'''
        assert before.count(old)==1
        after=before.replace(old,'')
        marker='        tp.end("loop_act-step_record")'
        assert after.count(marker)==1
        insert='''        # Explicit correction: rewards follow the same role-major order as act().
        for role in range(2):
            for initiator in acting_agents:
                population[agent_pairs[initiator, role]].store_buffer.remote(
                    "rewards", rewards[initiator, role]
                )
        # Audit actual buffers during the first twelve rounds; no policy changes.
        if i < 12:
            for agent_idx in range(anet.current_agents):
                events = [(k,j) for j in range(2) for k in acting_agents
                          if agent_pairs[k,j] == agent_idx]
                buf = ray.get(population[agent_idx].getattr.remote("train_buffer"))
                assert np.array_equal(buf["actions"], [actions[k,j] for k,j in events])
                assert np.array_equal(buf["rewards"], [rewards[k,j] for k,j in events])
                assert np.array_equal(buf["states"], [states_selected[k,j] for k,j in events])
'''
        after=after.replace(marker,insert+marker)
        namespace={};exec(compile(after,'<explicit-reward-order-correction>','exec'),runner.__dict__,namespace)
        runner.process_train=namespace['process_train'];record('process_train',before,after)
    (out/'corrections.json').write_text(json.dumps(dict(fix_loss=fix_loss,fix_order=fix_order,scope='Only DQN loss shape and/or reward append order. SAC unchanged. Original source files untouched. Not an exact source reproduction.',patches=records),indent=2))
