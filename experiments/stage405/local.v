// Each bank sees its own decision. Only the addressed bank commits.
module local_history(input clk, input reset, input [2:0] ctx, input commit,
    input [19:0] sample_us, output [1:0] arm, output probe);
wire [1:0] decisions [0:5];
wire [5:0] probes;
genvar i;
generate for(i=0;i<6;i=i+1) begin: banks
    history #(.N(1)) unit(clk,reset,3'b000,commit && ctx==i,
                         sample_us,decisions[i],probes[i]);
end endgenerate
assign arm=decisions[ctx];
assign probe=probes[ctx];
endmodule
