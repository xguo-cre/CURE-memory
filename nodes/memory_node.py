from agent.memory_utils import record_to_memory_items


def run_memory_node(state):
    memory_raw = list(state.get('memory_raw', []))
    memory_list = list(state.get('memory_list', []))
    pending_tool_records = list(state.get('pending_tool_records', []))
    pending_advise_records = list(state.get('pending_advise_records', []))
    pending_judge_records = list(state.get('pending_judge_records', []))
    new_records = pending_tool_records + pending_advise_records + pending_judge_records

    for record in new_records:
        raw_ref = len(memory_raw)
        memory_raw.append(record)
        memory_list.extend(record_to_memory_items(record, raw_ref))

    if pending_tool_records:
        memory_next = 'agent_judge_node'
    else:
        memory_next = 'lrm_rethink_node' if state.get('advises') else '__end__'

    return {
        'memory_raw': memory_raw,
        'memory_list': memory_list,
        'pending_tool_records': [],
        'pending_advise_records': [],
        'pending_judge_records': [],
        'memory_next': memory_next,
    }
