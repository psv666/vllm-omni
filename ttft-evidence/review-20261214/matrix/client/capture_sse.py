"""Preserve real received SSE and individual audio packets; no metric replay."""
import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
import time
import wave

import aiohttp
import soundfile as sf

from bench import SYSTEM_PROMPT


async def capture_one(client, row, salt, output):
    output.mkdir(parents=True,exist_ok=False)
    payload=dict(model='qwen3-omni-baseline',messages=[dict(role='system',content=SYSTEM_PROMPT),dict(role='user',content=row['target_text'])],modalities=['text','audio'],audio=dict(format='wav',voice='Ethan'),temperature=0.0,seed=42,max_tokens=2048,stream=True,stream_options=dict(include_usage=True),cache_salt=salt,voice='ethan')
    events=[];packets=[];text=[];pcm_parts=[];done=False;reasons=[];usage=None
    start=time.perf_counter()
    async with client.post('http://127.0.0.1:19121/v1/chat/completions',json=payload) as response:
        assert response.status==200, (response.status,(await response.text())[:1000])
        async for raw_line in response.content:
            received=time.perf_counter()-start
            wire=raw_line.decode()
            events.append(dict(elapsed_seconds=received,wire=wire))
            line=wire.strip()
            if not line.startswith('data:'):continue
            value=line[5:].strip()
            if value=='[DONE]':done=True;continue
            event=json.loads(value)
            assert not event.get('error'),event
            if event.get('usage'):usage=event['usage']
            for choice in event.get('choices',[]):
                if choice.get('finish_reason'):reasons.append(choice['finish_reason'])
                delta=choice.get('delta') or {};content=delta.get('content');encoded=(delta.get('audio') or {}).get('data')
                if event.get('modality')=='audio' or delta.get('role') in ['assistant_audio','audio']:
                    encoded=content or encoded
                elif isinstance(content,str) and content:text.append(content)
                if not encoded:continue
                original=base64.b64decode(encoded);sample_rate=24000
                if original.startswith(b'RIFF'):
                    samples,sample_rate=sf.read(io.BytesIO(original),dtype='int16',always_2d=True)
                    assert samples.shape[1]==1
                    pcm=samples[:,0].tobytes()
                else:pcm=original
                if not pcm:continue
                index=len(packets)
                (output/f'packet-{index:03d}.bin').write_bytes(original)
                with wave.open(str(output/f'packet-{index:03d}.wav'),'wb') as stream:
                    stream.setparams((1,2,sample_rate,0,'NONE','not compressed'));stream.writeframes(pcm)
                packets.append(dict(index=index,received_seconds=received,frames=len(pcm)//2,sample_rate=sample_rate,pcm_sha256=hashlib.sha256(pcm).hexdigest(),wire_sha256=hashlib.sha256(original).hexdigest()))
                pcm_parts.append(pcm)
    elapsed=time.perf_counter()-start
    final=b''.join(pcm_parts)
    assert done and text and final and any(final) and reasons and all(r=='stop' for r in reasons)
    assert len({p['sample_rate'] for p in packets})==1
    with wave.open(str(output/'final.wav'),'wb') as stream:
        stream.setparams((1,2,packets[0]['sample_rate'],0,'NONE','not compressed'));stream.writeframes(final)
    received_pcm=[]
    for packet in packets:
        with wave.open(str(output/f'packet-{packet["index"]:03d}.wav')) as stream:
            received_pcm.append(stream.readframes(stream.getnframes()))
    with wave.open(str(output/'final.wav')) as stream:final_pcm=stream.readframes(stream.getnframes())
    assert b''.join(received_pcm)==final_pcm==final
    (output/'received-sse.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events))
    record=dict(input_id=row['id'],request=payload,text=''.join(text),done=done,finish_reasons=reasons,usage=usage,packets=packets,frames=sum(p['frames'] for p in packets),pcm_sha256=hashlib.sha256(final).hexdigest(),packet_concat_equals_final=True,elapsed_seconds=elapsed,scope='Representative streaming correctness capture; packet arrival times are not a performance comparison.')
    (output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


async def capture_group(row,salt,folder):
    folder.mkdir(exist_ok=False)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as client:
        cold=await capture_one(client,row,salt,folder/'cold')
        overlap=await asyncio.gather(*(capture_one(client,row,salt,folder/f'overlap-{i}') for i in range(4)))
    return [cold,*overlap]
