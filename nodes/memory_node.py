from agent.memory_utils import append_memory_text, summarize_tool_record


def run_memory_node(state):
    pending_tool_records = state.get('pending_tool_records', [])
    if not pending_tool_records:
        return {
            'memory_text': state.get('memory_text', ''),
            'pending_tool_records': [],
        }

    summaries = [summary for record in pending_tool_records if (summary := summarize_tool_record(record))]
    memory_text = append_memory_text(state.get('memory_text', ''), summaries)
    return {
        'memory_text': memory_text,
        'pending_tool_records': [],
    }
