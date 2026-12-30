// Reuse one successor reducer. The first pass discovers the deepest
// repeated match while aggregating the depth-two fallback.
module scan #(parameter D=6)(
  input clk,load,start,first,input [5:0] addr,input [10:0] token,
  output reg done,output [25:0] pair);
(* ram_style="block" *) reg [10:0] ram[0:62];
reg [10:0] id;
reg [D*11-1:0] query,window;
reg [5:0] pos;
reg active,second;
wire [5:0] rd = start ? 0 : pos==62 ? 0 : pos+1;
reg [D:2] seen,repeated,common;
wire [D:2] matches_k;
genvar k;
generate for(k=2;k<=D;k=k+1) begin: comparators
  assign matches_k[k] = pos>=k && window[k*11-1:0]==query[k*11-1:0];
end endgenerate
wire [D:2] multiple = repeated | (seen & matches_k);
wire [D:2] intersection = matches_k[2] ? common & matches_k : common;
wire again = !second && |(multiple & ~intersection);
// The repeated lengths form a prefix. Requiring all of them selects
// exactly those endpoints that match the greatest qualifying length.
wire keep = (matches_k & repeated)==repeated;
reg [25:0] state;
assign pair = state;
wire [10:0] a = state[25:15], b = state[12:2];
wire [1:0] n = state[14:13], m = state[1:0];
wire [1:0] inc_n = n==3 ? 3 : n+1;
wire [1:0] inc_m = m==3 ? 3 : m+1;
always @(posedge clk) begin
  if(load) ram[addr] <= token;
  id <= ram[rd];
  if(load || (start && !first)) query <= {query[D*11-12:0],token};
  done <= !load && !start && active && pos==62 && !again;
  if(load) active <= 0;
  else if(start) begin
    active <= 1;
    pos <= 0;
    second <= 0;
    seen <= 0;
    common <= '1;
    repeated <= 0;
    state <= 0;
  end else if(active) begin
    window <= {window[D*11-12:0],id};
    pos <= pos==62 ? 0 : pos+1;
    if(pos==62) begin
      active <= again;
      second <= 1;
    end
    if(!second) begin
      seen <= seen | matches_k;
      repeated <= multiple;
      common <= intersection;
    end
    if(pos==62 && again) state <= 0;
    else if(second ? keep : matches_k[2]) begin
      if(n!=0 && id==a) state <= {a,inc_n,b,m};
      else if(m!=0 && id==b) state <= {b,inc_m,a,n};
      else state <= {id,2'd1,a,n};
    end
  end
end
endmodule
