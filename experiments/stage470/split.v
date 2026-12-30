// Four signed 8x6 products per beat. Four consecutive beats per output group.
// EN bit zero suppresses zero inputs, bit one suppresses zero weights.
module dot #(parameter EN=3, K=3)(
    input clk,input reset,input valid,input first,input last,
    input signed [7:0] x,input [23:0] weights,
    output reg result,output [59:0] sums);
reg v1,v2,v3,f1,f2,f3,l1,l2,l3;
always @(posedge clk) begin
    if(reset) begin
        v1<=0; v2<=0; v3<=0; result<=0;
    end else begin
        v1<=valid; v2<=v1; v3<=v2; result<=v3 && l3;
        f1<=first; f2<=f1; f3<=f2; l3<=l2; l1<=last; l2<=l1;
    end
end
wire [31:0] xbus;
wire [23:0] wbus;
wire [55:0] pbus;
wire [3:0] enables;
genvar i;
generate for(i=0;i<4;i=i+1) begin: lane
    wire signed [5:0] w=weights[i*6 +: 6];
    wire take=(!(EN & 1) || x!=0) && (!(EN & 2) || w!=0);
    reg signed [7:0] a;
    reg signed [5:0] b;
    reg signed [13:0] product;
    reg signed [7+K:0] lo;
    reg signed [13-K:0] hi;
    wire signed [K:0] low_weight={1'b0,b[K-1:0]};
    wire signed [5-K:0] high_weight=b[5:K];
    reg signed [14:0] acc;
    reg e1,e2,e3;
    assign xbus[i*8 +: 8]=a;
    assign wbus[i*6 +: 6]=b;
    assign pbus[i*14 +: 14]=product;
    assign enables[i]=e1;
    assign sums[i*15 +: 15]=acc;
    always @(posedge clk) begin
        if(reset) begin
            a<=0; b<=0; product<=0; acc<=0; e1<=0; e2<=0; e3<=0; lo<=0; hi<=0;
        end else begin
            e1<=valid && take;
            e2<=e1; e3<=e2;
            if(valid && take) begin a<=x; b<=w; end
            if(e1) begin lo<=a*low_weight; hi<=a*high_weight; end
            if(e2) product<=lo+(hi<<<K);
            if(v3) begin
                if(f3) acc<=e3 ? product : 0;
                else if(e3) acc<=acc+product;
            end
        end
    end
end endgenerate
endmodule
