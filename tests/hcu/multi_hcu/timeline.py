"""Render one validated write run as an offline, interactive batch timeline."""
import argparse
import json
from pathlib import Path

import analyze


def load_batches(directory):
    trace, _, links = analyze.load(directory / "latency.csv", analyze.PHASES, None)
    analyze.verify_client(directory / "client.log", trace, links)
    data = {}
    for (phase, number), queues in trace.items():
        start = min(seq[0][0] for seq in queues.values())
        rows = []
        for gpu, disk in links:
            op, owner, _ = analyze.plan(phase, number, gpu)
            for rep, (a, b) in enumerate(queues[gpu, disk]):
                rows.append([disk, gpu, owner, rep, analyze.WIDTH[op], a - start, b - start])
        data[phase + str(number)] = rows
    return data


HTML = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>8 HCU × 4 SSD · 32 路读写时间轴</title>
<style>
*{box-sizing:border-box}body{font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;background:#f4f7fa;color:#132f45;margin:0;padding:18px}
main{max-width:1480px;margin:auto}h1{font-size:23px;line-height:1.3;margin:0 0 10px}header,nav,.legend{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
button{border:1px solid #d6e1e8;background:white;cursor:pointer;color:#304e68;border-radius:6px;padding:5px 12px;font:inherit}button:hover{border-color:#206487}button[aria-pressed=true]{background:#173f5e;color:white;border-color:#173f5e}nav{gap:5px}#stats{font-size:15px;font-weight:600}#summary{padding:8px 0;color:#365065}.legend{font-size:12px;color:#425c6e}.legend span:before{display:inline-block;content:"";width:12px;height:10px;border-radius:2px;background:#1267aa;margin-right:5px}.legend span+span:before{background:#008276}
#scroll{overflow:auto;background:white;border:1px solid #dde6ed;border-radius:10px;padding:5px 12px 10px}#body{min-width:790px}
.group{display:grid;grid-template-columns:85px 58px 1fr;margin-top:7px}
.label{grid-row:span 8;display:flex;flex-direction:column;justify-content:center;background:#f0f4f8;border-radius:5px;text-align:center;font-size:12px;color:#4d687b}.label b{font-size:17px;color:#183a54}
.name{font:11px/17px Consolas,monospace;text-align:center;color:#476078}.track{position:relative;height:17px;background:#f3f6f9;border-bottom:1px solid white}
.bar{position:absolute;top:2px;bottom:2px;cursor:crosshair;background:#1469ab;border-right:1px solid #ffffff77}.bar:nth-child(even){opacity:.81}.read{background:#008276}.bar:hover{background:#152b43;opacity:1;outline:1px solid #132c44;z-index:4}
#axis{height:23px;position:relative;margin-left:143px;margin-right:0;color:#5c7082;font-size:11px}.tick{position:absolute;transform:translateX(-50%);top:4px}.grid{position:absolute;border-left:1px solid #cddae4;height:100%;pointer-events:none}#axis:before{content:"时间 / ms";position:absolute;left:-78px;top:3px}
#tip{display:none;position:fixed;pointer-events:none;background:#112e46;color:white;padding:10px 13px;border-radius:6px;font-size:13px;z-index:6;box-shadow:0 6px 18px #19364740;white-space:nowrap}
.note{font-size:12px;color:#51687b;margin:9px 0}.early{background:#fff1d8}.early b{color:#945400}.cut{position:absolute;top:0;bottom:0;border-left:2px dashed #c28124;pointer-events:none}.hint{position:absolute;top:0;bottom:0;display:flex;justify-content:center;align-items:center;color:#8d5200;background:#fff6e4;font-weight:600;pointer-events:none}
@media(max-width:900px){body{padding:8px}h1{font-size:19px}}
</style>
<main><header><h1>8 HCU × 4 SSD · 32 路读写时间轴</h1><div class="legend"><span>写入 · 2 MiB / 批</span><span>读取 · 16 MiB / 批</span></div></header>
<nav id="modes" aria-label="测试阶段"></nav>
<header id="summary"><div id="desc"></div><div id="stats"></div></header>
<div id="scroll"><div id="body"></div></div>
<p class="note">时间从本轮首批提交开始。每条色块表示一次主机侧批次计时，含等待与流同步，写入还含 BatchFlush。色块交替深浅用于区分批次，悬停或点按可查看详情。每盘下方标注该盘最后完成时刻。总带宽按本轮总字节数除以首批开始至末批结束的时间计算。</p>
<p class="note">数据来自 latency.csv 中通过校验的 4,992 条批次记录。各轮时间轴独立缩放，计时间隔无法直接代表设备利用率。</p></main>
<div id="tip"></div>
<script>
const db=__DB__, $=id=>document.getElementById(id), ms=t=>(t/1e6).toFixed(2);
const buttons=Object.keys(db).map(key=>{
 const b=document.createElement('button');b.textContent=key.startsWith('write')?'并发写入':(key.startsWith('mixed')?'混合读写 ':'交叉读 ')+key.slice(-1);
 b.onclick=()=>draw(key);$('modes').append(b);return b;
});
let rows;
function draw(key){
 $('tip').style.display='none';rows=db[key];buttons.forEach((b,i)=>b.setAttribute('aria-pressed',Object.keys(db)[i]===key));
 const end=Math.max(...rows.map(r=>r[6])),pages=rows.reduce((s,r)=>s+r[4],0);
 const step=(end>1e8?25:end>6e7?10:5)*1e6,limit=Math.ceil(end/step)*step,pct=t=>100*t/limit+'%';
 const last=d=>Math.max(...rows.filter(r=>r[0]===d).map(r=>r[6]));
 const disks=[...new Set(rows.map(r=>r[0]))].sort((a,b)=>a-b);
 const order=disks.slice().sort((a,b)=>last(a)-last(b));
 const first=order[0],slowest=order[order.length-1];
 const write=key==='write1',delta=ms(end-last(first));
 $('stats').textContent=(pages/262144)+' GiB  ·  '+ms(end)+' ms  ·  '+(pages/262144*1e9/end).toFixed(2)+' GiB/s';
 $('desc').textContent=write?'SSD'+first+' 最先写完，比最后完成的 SSD'+slowest+' 提前 '+delta+' ms。':key.startsWith('mixed')?(key==='mixed1'?'偶数卡写入，奇数卡交叉读取。':'奇数卡写入，偶数卡交叉读取。'):'每张卡读取同盘上卡号向后轮转 '+key.slice(-1)+' 位的写入区。';
 let h='<div id="axis">',lines='';
 for(let t=0;t<=limit;t+=step){h+='<span class="tick" style="left:'+pct(t)+'">'+t/1e6+'</span>';lines+='<i class="grid" style="left:'+pct(t)+'"></i>'}
 h+='</div>';
 for(const d of disks){
 const marked=write&&d===first;
 h+='<div class="group"><div class="label '+(marked?'early':'')+'"><b>SSD '+d+'</b>'+ms(last(d))+' ms</div>';
 for(let g=0;g<8;g++){
 h+='<div class="name">HCU '+g+'</div><div class="track">';
 rows.forEach(([disk,gpu,source,rep,p,a,b],idx)=>{if(disk===d&&gpu===g)h+='<i class="bar '+(p===512?'':'read')+'" data-i="'+idx+'" style="left:'+pct(a)+';width:'+pct(b-a)+'"></i>'});
 h+=lines;
 if(marked)h+='<div class="cut" style="left:'+pct(last(first))+'"></div><div class="hint" style="left:'+pct(last(first))+';right:'+pct(limit-end)+'">'+(g===3?'提前 '+delta+' ms 完成':'')+'</div>';
 h+='</div>';
 }
 h+='</div>';
 }
 $('body').innerHTML=h;
}
function hover(e){
 const t=$('tip'),id=e.target.dataset.i;if(id==null){t.style.display='none';return}
 const [d,g,s,r,p,a,b]=rows[id];
 t.innerHTML='<b>SSD '+d+' · HCU '+g+' · QID '+(g+1)+'</b><br>'+(p===512?'写入':'读取')+' HCU '+s+' 区 · 第 '+(r+1)+' 批 · '+p/256+' MiB<br>'+ms(a)+' – '+ms(b)+' ms<br>耗时 '+((b-a)/1e6).toFixed(3)+' ms';
 t.style.display='block';t.style.left=Math.max(4,Math.min(innerWidth-t.offsetWidth-10,e.clientX+14))+'px';t.style.top=Math.max(4,Math.min(innerHeight-t.offsetHeight-8,e.clientY+12))+'px';
}
$('body').onpointermove=hover;$('body').onclick=hover;$('body').onpointerleave=()=>{$('tip').style.display='none'};draw('write1');
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="directory containing latency.csv and client.log")
    args = parser.parse_args()
    data = load_batches(args.run_dir)
    output = args.run_dir / "timeline.html"
    output.write_text(HTML.replace("__DB__", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    print(output)
