"""Compact model-facing feedback while preserving full execution artifacts."""
import copy


def compact_prediction(prediction):
    def compact(value, depth=0):
        if isinstance(value,str) and len(value)>2000:
            return {'excerpt':value[:2000],'omitted_characters':len(value)-2000}
        if isinstance(value,list):
            result=[compact(v,depth+1) for v in value[:32]]
            if len(value)>32:result.append({'omitted_items':len(value)-32})
            return result
        if isinstance(value,dict):
            return {k:({'catalog_entries':len(v)} if k=='available_apis' and isinstance(v,list)
                       else compact(v,depth+1)) for k,v in value.items()}
        return copy.deepcopy(value)
    result=compact(prediction)
    # The complete tool order and exact arguments are small and essential evidence.
    if 'tool_call_trace' in prediction:
        result['tool_call_trace']=[{**{k:copy.deepcopy(call.get(k)) for k in ('tool_name','api_name','params')},
                                    'result':compact(call.get('result'))}
                                   for call in prediction['tool_call_trace']]
    return result
