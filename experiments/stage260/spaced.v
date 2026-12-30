// Load 63 prompt IDs in order, then scan with the current suffix.
// The first start reuses the prefill history. Subsequent starts shift one ID.
module scan #(parameter D=6, EXTRA=0, THIN=0)(
  input clk,load,start,first,input [5:0] addr,input [10:0] token,
  output reg done,output [25:0] pair);
(* ram_style="block" *) reg [10:0] ram[0:62];
reg [10:0] id;
reg [D*11-1:0] query,window;
reg [5:0] pos;
reg active;
wire [5:0] rd = start ? 0 : pos==62 ? 0 : pos+1;
always @(posedge clk) begin
  if(load) ram[addr] <= token;
  id <= ram[rd];
  if(load || (start && !first)) query <= {query[D*11-12:0],token};
  done <= !load && !start && active && pos==62;
  if(load) active <= 0;
  else if(start) begin
    active <= 1;
    pos <= 0;
  end else if(active) begin
    window <= {window[D*11-12:0],id};
    pos <= pos+1;
    if(pos==62) active <= 0;
  end
end
wire [25:0] best[1:D];
assign best[1] = 0;
genvar k;
generate for(k=2;k<=D;k=k+1) begin: reducers
  reg [25:0] state;
  reg repeated;
  localparam GAP = k+EXTRA;
  reg [GAP-1:0] mature;
  reg [GAP-2:0] cooldown;
  wire matched = pos>=k && window[11*k-1:0]==query[11*k-1:0];
  wire accept = matched && (!THIN || cooldown==0);
  always @(posedge clk) begin
    if(start) begin
      mature <= 0;
      cooldown <= 0;
    end else if(active) begin
      mature <= {mature[GAP-2:0],matched | mature[0]};
      cooldown <= (cooldown<<1) | accept;
    end
  end
  wire [10:0] a = state[25:15], b = state[12:2];
  wire [1:0] n = state[14:13], m = state[1:0];
  wire [1:0] inc_n = n==3 ? 3 : n+1;
  wire [1:0] inc_m = m==3 ? 3 : m+1;
  always @(posedge clk) begin
    if(start) begin
      state <= 0;
      repeated <= 0;
    end else if(active && accept) begin
      repeated <= mature[GAP-1];
      if(n!=0 && id==a) state <= {a,inc_n,b,m};
      else if(m!=0 && id==b) state <= {b,inc_m,a,n};
      else state <= {id,2'd1,a,n};
    end
  end
  assign best[k] = (k==2 || repeated) ? state : best[k-1];
end endgenerate
assign pair = best[D];
endmodule
