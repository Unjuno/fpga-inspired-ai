// Supply the previous target on start. Prefill controls whether that
// observation may update confidence. Advance history even without writes.
module tier #(parameter W=16)(input clk,start,first,admit,train,input [10:0] observed,
  input [5:0] address,input [W-1:0] tag,input enough,
  output reg hit,output reg [10:0] suggestion,output reg [1:0] confidence);
(* ram_style="block" *) reg [W+13:0] ram[0:127];
reg [W+13:0] entry;
reg [63:0] victim;
reg [7:0] clear_count;
reg [2:0] phase;
reg write_valid,way,match0;
reg [10:0] data0;
reg [1:0] count0;
wire tag_ok = entry[W+11] && entry[W+10:11]==tag;
wire [1:0] next_count = !hit ? 1 : !train ? confidence :
  suggestion==observed ? (confidence==3 ? 3 : confidence+1) :
                         (confidence==0 ? 0 : confidence-1);
always @(posedge clk) begin
  if(start && first) begin
    clear_count <= 0;
    victim <= 0;
  end else if(clear_count<128) clear_count <= clear_count+1;
  else if(start && admit && write_valid && !hit)
    victim[address] <= !victim[address];
  if(clear_count<128) ram[clear_count[6:0]] <= 0;
  else if(start && !first && admit && write_valid)
    ram[{address,way}] <= {next_count,1'b1,tag,observed};
  phase <= start ? 3'b001 : {phase[1:0],1'b0};
  entry <= ram[{address,phase[1]}];
  if(phase[1]) begin
    match0 <= tag_ok;
    data0 <= entry[10:0];
    count0 <= entry[W+13:W+12];
  end
  if(start) begin
    hit <= 0;
    write_valid <= 0;
  end else if(phase[2]) begin
    hit <= enough && (match0 || tag_ok);
    suggestion <= match0 ? data0 : entry[10:0];
    confidence <= match0 ? count0 : entry[W+13:W+12];
    write_valid <= enough;
    way <= match0 ? 0 : tag_ok ? 1 : victim[address];
  end
end
endmodule

module cache(input clk,start,first,input [10:0] observed,
             output hit,output [10:0] suggestion);
reg [10:0] a,b,c;
reg [1:0] depth,shared_count;
reg [6:0] past;
wire hit2,hit3;
wire raw = hit2 || hit3;
wire prefill = past<63;
wire admit = ADMIT_RULE;
always @(posedge clk) if(start) begin
  a <= b; b <= c; c <= observed;
  depth <= first ? 0 : depth==3 ? 3 : depth+1;
  past <= first ? 0 : past+1;
  if(first) shared_count <= 1;
  else if(prefill && raw) begin
    if(suggestion==observed && shared_count!=3) shared_count <= shared_count+1;
    if(suggestion!=observed && shared_count!=0) shared_count <= shared_count-1;
  end
end
wire [10:0] v2,v3;
wire [1:0] conf2,conf3;
wire [5:0] index2 = b[5:0]+{c[2:0],3'b0};
wire [5:0] index3 = a[5:0]+{b[2:0],3'b0};
tier #(.W(16)) short_key(clk,start,first,admit,prefill && !hit3,observed,index2,{b[10:6],c},depth>=2,hit2,v2,conf2);
tier #(.W(27)) long_key(clk,start,first,admit,prefill,observed,index3,{a[10:6],b,c},depth>=3,hit3,v3,conf3);
assign hit = raw && (CONF_RULE);
assign suggestion = hit3 ? v3 : v2;
endmodule
