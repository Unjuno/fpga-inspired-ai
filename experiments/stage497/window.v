// Each accepted request owns its slot until the engine consumes it.
// Reset requires the upstream memory to flush all outstanding responses.
module windowed #(parameter D=4, W=D<=1 ? 1 : $clog2(D))(
    input clk,input reset,input [1:0] req,input [9:0] id0,id1,output [1:0] grant,
    output request,input accept,output [11:0] address,output [W-1:0] ticket,
    input response,input [W-1:0] returned,input [31:0] din,
    output result,output reg [9:0] tag,output [59:0] sums);
reg active;
reg [9:0] current;
reg [1:0] beat;
wire issue;
wire [9:0] job;
dispatch queue(clk,reset,req,id0,id1,!active,grant,issue,job);
reg [W-1:0] rd,wr;
reg [W:0] used;
reg [D-1:0] filled;
reg [31:0] data[0:D-1];
reg [11:0] meta[0:D-1];
wire ready;
wire pop=filled[rd] && ready;
assign address={current,beat};
assign ticket=wr;
assign request=!reset && active && (used<D || pop);
wire push=request && accept;
wire [11:0] front=meta[rd];
wire [31:0] unused;
head engine(clk,reset,filled[rd],front[1:0]==0,front[1:0]==3,data[rd],ready,unused,result,sums);
always @(posedge clk) begin
    if(reset) begin
        active<=0; current<=0; beat<=0; rd<=0; wr<=0; used<=0; filled<=0; tag<=0;
    end else begin
        if(issue) begin active<=1; current<=job; end
        if(push) begin
            meta[wr]<=address;
            wr<=D==1 ? 0 : wr+1'b1;
            beat<=beat+1'b1;
            if(beat==3) active<=0;
        end
        if(response) begin data[returned]<=din; filled[returned]<=1; end
        if(pop) begin
            filled[rd]<=0;
            rd<=D==1 ? 0 : rd+1'b1;
            if(front[1:0]==3) tag<=front[11:2];
        end
        used<=used+push-pop;
    end
end
endmodule
