// S time slots per accepted word, P multipliers per slot.
module dot #(parameter S=2, P=4/S)(
    input clk,input reset,input valid,input first,input last,
    input [3:0] mask,input signed [7:0] x,input [23:0] weights,
    output reg result,output [59:0] sums);
reg [1:0] phase;
wire busy=valid || phase!=0;
reg init,finish;
reg [2:0] v,f,l;
always @(posedge clk) begin
    if(reset) begin
        phase<=0; init<=0; finish<=0;
        v<=0; f<=0; l<=0; result<=0;
    end else begin
        if(valid) begin init<=first; finish<=last; end
        if(busy) phase<=(phase==S-1) ? 0 : phase+1;
        v<={v[1:0],busy};
        f<={f[1:0],valid ? first : init};
        l<={l[1:0],(phase==S-1) && (valid ? last : finish)};
        result<=v[2] && l[2];
    end
end
genvar i,j;
generate for(i=0;i<P;i=i+1) begin: lane
    wire [1:0] index=phase*P+i;
    wire signed [5:0] w=weights[index*6 +: 6];
    wire take=busy && mask[index];
    reg signed [7:0] a;
    reg signed [5:0] b;
    wire signed [3:0] low_weight={1'b0,b[2:0]};
    wire signed [2:0] high_weight=b[5:3];
    reg signed [10:0] lo,hi;
    reg signed [13:0] product;
    reg [2:0] en;
    reg signed [14:0] acc[0:S-1];
    integer n;
    for(j=0;j<S;j=j+1) begin: slot
        assign sums[(j*P+i)*15 +: 15]=acc[j];
    end
    always @(posedge clk) begin
        if(reset) begin
            a<=0; b<=0; product<=0; en<=0; lo<=0; hi<=0;
            for(n=0;n<S;n=n+1) acc[n]<=0;
        end else begin
            en<={en[1:0],take};
            if(take) begin a<=x; b<=w; end
            if(en[0]) begin lo<=a*low_weight; hi<=a*high_weight; end
            if(en[1]) product<=lo+(hi<<<3);
            if(v[2]) begin
                for(n=0;n<S-1;n=n+1) acc[n]<=acc[n+1];
                acc[S-1]<=(f[2] ? 15'sd0 : acc[0])+(en[2] ? product : 14'sd0);
            end
        end
    end
end endgenerate
endmodule
